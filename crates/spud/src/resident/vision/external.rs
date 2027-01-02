//! Muse Glimmer and Pixtral GGUF vision. Model equations follow the MIT
//! llama.cpp 65c9b1582 mtmd graphs. No projector weights survive encoding.
use super::*;
use crate::ops::{
    Matrix,
    act::{self, Op},
    norm::Norm,
};
use crate::resident::{
    auxiliary::{Weights, project},
    gpu::Argument,
};
use spud_format::{ModelSpec, layout::Encoding::*};
use std::path::Path;

pub(in crate::resident) struct Projector {
    weights: Weights,
    muse: bool,
    d: usize,
    f: usize,
    h: usize,
    layers: usize,
    mean: [f32; 3],
    std: [f32; 3],
    stage: usize,
}
pub(super) fn grid(a: u32, b: u32, limit: usize, muse: bool) -> Result<(usize, usize)> {
    ensure!(
        a.min(b) > 0 && a.max(b) <= 64 * a.min(b),
        "extreme image aspect ratio"
    );
    ensure!(
        matches!(limit, FULL_HD | NATIVE) || (8..=QWEN_NATIVE).contains(&limit),
        "unsupported vision token limit"
    );
    let (a, b) = image::fit(a, b, limit);
    let (x, y) = (a as f64, b as f64);
    let cap = limit.min(if muse { 4096 } else { 3025 });
    let scale = (cap as f64 / (x * y)).sqrt().min(1. / 28.);
    if muse {
        let (u, v) = (x * scale, y * scale);
        let mut best = None;
        let mut error = f64::INFINITY;
        for h in [v.floor(), v.ceil()] {
            for w in [u.floor(), u.ceil()] {
                let delta = (h / w - y / x).abs();
                if w >= 1. && h >= 1. && w * h <= cap as f64 && delta < error {
                    best = Some((w as usize, h as usize));
                    error = delta;
                }
            }
        }
        if let Some(grid) = best {
            return Ok(grid);
        }
    }
    // Pixtral bounds the longest side before padding each dimension to 28.
    let factor = (x.max(y) / 1540.).max(1.);
    let side = |a: f64| {
        ((a / factor).round_ties_even() as usize)
            .div_ceil(28)
            .max(1)
    };
    let (w, h) = (side(x), side(y));
    if !muse && w * h <= cap {
        return Ok((w, h));
    }
    let w = ((x * scale) as usize).clamp(1, cap);
    Ok((w, ((y * scale) as usize).clamp(1, cap / w)))
}

impl Projector {
    pub fn storage_bytes(&self) -> (u64, Option<u64>) {
        (
            self.weights.entries.values().map(|e| e.bytes).sum(),
            self.weights.file.metadata().ok().map(|m| m.len()),
        )
    }

    pub fn open(path: &Path, spec: &ModelSpec) -> Result<Self> {
        let weights = Weights::open(path)?;
        let meta = &weights.meta;
        let muse = spec.family_id == spud_format::families::muse::ID;
        let (d, f, h, layers) = if muse {
            (1536, 8960, 6656, 50)
        } else {
            (2048, 6144, 3072, 30)
        };
        let kind = meta
            .get("clip.vision.projector_type")
            .or_else(|| meta.get("clip.projector_type"));
        ensure!(
            meta.get("clip.has_vision_encoder") == Some(&serde_json::json!(true))
                && kind.and_then(|v| v.as_str())
                    == Some(if muse { "muse-glimmer-1.5" } else { "pixtral" })
                && (muse || spec.is_nemochonk())
                && h == spec.hidden_size,
            "projector and target are incompatible"
        );
        for (name, n) in [
            ("projection_dim", h),
            ("patch_size", 14),
            ("embedding_length", d),
            ("feed_forward_length", f),
            ("block_count", layers),
            ("attention.head_count", 16),
            ("spatial_merge_size", 2),
        ] {
            ensure!(
                meta.get(&format!("clip.vision.{name}"))
                    .and_then(|v| v.as_u64())
                    == Some(n as u64),
                "bad vision {name}"
            );
        }
        let channel = |name: &str| -> Result<[f32; 3]> {
            Ok(serde_json::from_value(
                meta.get(name)
                    .context("missing pixel normalization")?
                    .clone(),
            )?)
        };
        let mean = channel("clip.vision.image_mean")?;
        let std = channel("clip.vision.image_std")?;
        ensure!(mean.iter().all(|v| v.is_finite()) && std.iter().all(|&v| v.is_finite() && v > 0.));
        let matrix = |name: &str, k: usize, n: usize| -> Result<()> {
            weights.check(&format!("{name}.weight"), &[k, n], &[Q8_0, F16, F32])?;
            Ok(())
        };
        let vector = |name: &str, n: usize| -> Result<()> {
            weights.check(name, &[n], &[F32])?;
            Ok(())
        };
        let norm = |name: &str| -> Result<()> {
            vector(&format!("{name}.weight"), d)?;
            if muse {
                vector(&format!("{name}.bias"), d)?;
            }
            Ok(())
        };
        weights.check("v.patch_embd.weight", &[14, 14, 3, d], &[F16, F32])?;
        if muse && weights.entries.contains_key("v.patch_embd.weight.1") {
            weights.check("v.patch_embd.weight.1", &[14, 14, 3, d], &[F16, F32])?;
        }
        norm("v.pre_ln")?;
        for i in 0..layers {
            for name in ["ln1", "ln2"] {
                norm(&format!("v.blk.{i}.{name}"))?;
            }
            for (name, k, n) in [
                ("attn_q", d, d),
                ("attn_k", d, d),
                ("attn_v", d, d),
                ("attn_out", d, d),
                ("ffn_up", d, f),
                ("ffn_down", f, d),
            ] {
                let key = format!("v.blk.{i}.{name}");
                matrix(&key, k, n)?;
                if muse {
                    vector(&format!("{key}.bias"), n)?;
                }
            }
            if !muse {
                matrix(&format!("v.blk.{i}.ffn_gate"), d, f)?;
            }
        }
        if muse {
            norm("v.post_ln")?;
            weights.check("v.position_embd.weight", &[d, 1024], &[F32])?;
            matrix("mm.0", 4 * d, 4096)?;
            matrix("mm.1", 4096, 4096)?;
            matrix("mm.2", 4096, h)?;
        } else {
            vector("mm.input_norm.weight", d)?;
            vector("v.token_embd.img_break", h)?;
            matrix("mm.patch_merger", 4 * d, d)?;
            matrix("mm.1", d, h)?;
            matrix("mm.2", h, h)?;
        }
        let stage = weights
            .entries
            .values()
            .map(|e| e.bytes as usize)
            .max()
            .context("empty projector")?;
        ensure!(stage <= 128 << 20);
        Ok(Self {
            weights,
            muse,
            d,
            f,
            h,
            layers,
            mean,
            std,
            stage,
        })
    }

    pub fn append(
        &self,
        images: &mut Vec<Image>,
        url: &str,
        ids: &mut Vec<u32>,
        max: usize,
        budget: &mut Budget,
    ) -> Result<()> {
        use image_crate::ImageDecoder;
        let digest: [u8; 32] = Sha256::digest(url.as_bytes()).into();
        let cached = budget.take(digest);
        let mut decoder = None;
        let (w, h) = if let Some(hit) = &cached {
            (hit.w, hit.h)
        } else {
            let input = image::decoder(url)?;
            let (a, b) = input.dimensions();
            decoder = Some(input);
            grid(a, b, max, self.muse)?
        };
        let separators = if self.muse { 0 } else { h - 1 };
        let slots = w * h + separators + if self.muse { 2 } else { 1 };
        budget.reserve(
            ids.len(),
            slots,
            w * h * 28 * 28 * 3 + (w * h + separators) * self.h * 4,
        )?;
        if self.muse {
            ids.push(200080);
        }
        if let Some(mut hit) = cached {
            hit.start = ids.len();
            images.push(hit);
        } else {
            let src = image::decode(decoder.context("missing image")?)?;
            let rgb = imageops::resize(
                &src,
                (w * 28) as u32,
                (h * 28) as u32,
                if self.muse {
                    imageops::FilterType::Lanczos3
                } else {
                    imageops::FilterType::CatmullRom
                },
            );
            images.push(Image {
                start: ids.len(),
                w,
                h,
                digest,
                rgb,
                embedding: vec![],
                backend: None,
            });
        }
        for y in 0..h {
            if y > 0 && !self.muse {
                ids.push(12);
            }
            ids.extend(std::iter::repeat_n(if self.muse { 200092 } else { 10 }, w));
        }
        ids.push(if self.muse { 200081 } else { 13 });
        Ok(())
    }

    fn buffers(&self, n: usize) -> [usize; 7] {
        let (d, f) = (self.d, self.f);
        let pack = ((n + 64) * f * 36 / 32)
            .max(n * f * 2)
            .max((n / 4 + 64) * 4 * d * 2);
        [
            n * f * 4,
            if self.muse { 0 } else { n * f * 4 },
            pack,
            n * d * 4,
            n * d * 4,
            self.stage,
            d * 4,
        ]
    }
    pub fn encode(
        &self,
        g: &mut Gpu,
        images: &mut [Image],
        space: &[Span],
        headroom: u64,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<()> {
        for image in images {
            if image.cached_for(Device::Gpu) {
                continue;
            }
            ensure!(!cancelled(), "image encoding cancelled");
            let (width, height) = (2 * image.w, 2 * image.h);
            let (d, f, n) = (self.d, self.f, width * height);
            let mut pool = super::super::residency::Pool::from_spans(space);
            let sizes = self.buffers(n);
            let mut spans = sizes.map(|bytes| pool.take(bytes));
            let extra: usize = spans
                .iter()
                .zip(sizes)
                .filter(|(s, _)| s.is_none())
                .map(|(_, n)| n.next_multiple_of(256))
                .sum();
            if extra > 0 {
                let live = super::super::sequence::guard(headroom)?;
                let available = live.dxgi_budget.saturating_sub(live.dxgi_used);
                ensure!(
                    available >= extra as u64 + (128 << 20) && g.try_dynamic_pool(extra)?,
                    "vision requires {extra} more GPU scratch bytes plus reserve, {available} available. Lower --vision-max-tokens or increase --prefill-chunk"
                );
            }
            let result = (|| -> Result<()> {
                if extra > 0 {
                    let mut spill = super::super::residency::Pool::from_spans(&[g
                        .dynamic_pool()
                        .context("vision scratch missing")?]);
                    for (slot, bytes) in spans.iter_mut().zip(sizes) {
                        if slot.is_none() {
                            *slot = spill.take(bytes);
                        }
                    }
                    super::super::sequence::guard(headroom)?;
                }
                let [up, gate, pack, x, tmp, stage, gain] =
                    spans.map(|s| s.expect("planned vision span"));
                // The FFN is idle during attention. Its up buffer fits three
                // dense Q/K/V planes. Muse only needs gate after the shuffle.
                let q = up.floats(0, n * d);
                let k = up.floats(n * d, n * d);
                let v = up.floats(2 * n * d, n * d);
                let gate = if self.muse { x } else { gate };
                let mut pixels = Vec::with_capacity(n * 588);
                for t in 0..n {
                    for c in 0..3 {
                        for y in 0..14 {
                            for u in 0..14 {
                                let rgb = image.rgb.get_pixel(
                                    (14 * (t % width) + u) as u32,
                                    (14 * (t / width) + y) as u32,
                                );
                                pixels.push((rgb[c] as f32 / 255. - self.mean[c]) / self.std[c]);
                            }
                        }
                    }
                }
                tmp.upload(&pixels)?;
                let mut buf = vec![0u8; 4 << 20];
                let mut pass = Pass {
                    g,
                    p: self,
                    buf: &mut buf,
                    stage,
                    gain,
                    pack,
                };
                // New Muse projectors split the temporal convolution. A still
                // occupies both time slots. Older files already store W0 + W1.
                pass.patch("v.patch_embd.weight", tmp, x, n)?;
                if self.muse && self.weights.entries.contains_key("v.patch_embd.weight.1") {
                    pass.patch("v.patch_embd.weight.1", tmp, q, n)?;
                    act::apply(g, x, n * d, Op::Add(q))?;
                }
                if self.muse {
                    let pos = pass.load("v.position_embd.weight")?;
                    g.launch(
                        c"aux_position",
                        n * d / 256,
                        256,
                        &mut [
                            x.into(),
                            pos.into(),
                            (width as u32).into(),
                            (height as u32).into(),
                        ],
                    )?;
                }
                pass.norm("v.pre_ln", x, x, n)?;
                for i in 0..self.layers {
                    ensure!(!cancelled(), "cancelled during image encoding");
                    if i % 8 == 0 {
                        super::super::sequence::guard(headroom)?;
                    }
                    let key = |s: &str| format!("v.blk.{i}.{s}");
                    pass.norm(&key("ln1"), x, tmp, n)?;
                    for (name, dst) in [("attn_q", q), ("attn_k", k), ("attn_v", v)] {
                        pass.mul(&key(name), tmp, dst, n, d, d, 0)?;
                    }
                    g.launch(
                        c"aux_rope",
                        n * d / 512,
                        256,
                        &mut [
                            q.into(),
                            k.into(),
                            ((d / 16) as u32).into(),
                            (width as u32).into(),
                            u32::from(self.muse).into(),
                        ],
                    )?;
                    let local = self.muse && (i + 1) % 4 != 0 && i + 1 != self.layers;
                    g.launch(
                        c"aux_attention",
                        n * 16,
                        32,
                        &mut [
                            q.into(),
                            k.into(),
                            v.into(),
                            tmp.into(),
                            Argument::Buffer(0),
                            0u32.into(),
                            (n as u32).into(),
                            ((d / 16) as u32).into(),
                            (if local { width as u32 } else { 0 }).into(),
                            0u32.into(),
                        ],
                    )?;
                    pass.mul(&key("attn_out"), tmp, q, n, d, d, 0)?;
                    act::apply(g, x, n * d, Op::Add(q))?;
                    pass.norm(&key("ln2"), x, tmp, n)?;
                    pass.mul(&key("ffn_up"), tmp, up, n, d, f, u32::from(self.muse))?;
                    let active = if self.muse {
                        up
                    } else {
                        pass.mul(&key("ffn_gate"), tmp, gate, n, d, f, 0)?;
                        act::apply(g, gate, n * f, Op::SwiGlu(up))?;
                        gate
                    };
                    pass.mul(&key("ffn_down"), active, tmp, n, f, d, 0)?;
                    act::apply(g, x, n * d, Op::Add(tmp))?;
                }
                pass.norm(
                    if self.muse {
                        "v.post_ln"
                    } else {
                        "mm.input_norm"
                    },
                    x,
                    x,
                    n,
                )?;
                g.launch(
                    c"aux_shuffle",
                    n * d / 256,
                    256,
                    &mut [
                        x.into(),
                        tmp.into(),
                        (width as u32).into(),
                        (d as u32).into(),
                    ],
                )?;
                let rows = n / 4;
                if self.muse {
                    pass.mul("mm.0", tmp, up, rows, 4 * d, 4096, 1)?;
                    pass.mul("mm.1", up, gate, rows, 4096, 4096, 1)?;
                    pass.mul("mm.2", gate, up, rows, 4096, self.h, 0)?;
                } else {
                    pass.mul("mm.patch_merger", tmp, up, rows, 4 * d, d, 0)?;
                    pass.mul("mm.1", up, gate, rows, d, self.h, 2)?;
                    pass.mul("mm.2", gate, up, rows, self.h, self.h, 0)?;
                }
                let mut projected = vec![0f32; rows * self.h];
                up.read(&mut projected)?;
                if self.muse {
                    image.embedding = projected;
                } else {
                    let mut sep = vec![0f32; self.h];
                    pass.load("v.token_embd.img_break")?.read(&mut sep)?;
                    for (j, row) in projected.chunks_exact(image.w * self.h).enumerate() {
                        if j > 0 {
                            image.embedding.extend_from_slice(&sep);
                        }
                        image.embedding.extend_from_slice(row);
                    }
                }
                ensure!(
                    image.embedding.iter().all(|v| v.is_finite()),
                    "nonfinite vision output"
                );
                image.backend = Some(Device::Gpu);
                image.release_pixels();
                Ok(())
            })();
            if extra > 0 {
                g.sync_compute()?;
                g.release_dynamic_pool()?;
            }
            result?;
        }
        Ok(())
    }
}

struct Pass<'a> {
    p: &'a Projector,
    g: &'a Gpu,
    buf: &'a mut [u8],
    stage: Span,
    gain: Span,
    pack: Span,
}
impl Pass<'_> {
    fn load(&mut self, name: &str) -> Result<Span> {
        self.p.weights.load(name, self.stage, self.buf)
    }
    fn patch(&mut self, key: &str, x: Span, y: Span, rows: usize) -> Result<()> {
        let matrix = Matrix {
            data: self.load(key)?,
            k: 588,
            n: self.p.d,
            enc: self.p.weights.entries[key].encoding,
        };
        project(self.g, matrix, x, self.pack, y, rows)
    }
    fn norm(&mut self, key: &str, x: Span, out: Span, n: usize) -> Result<()> {
        let gain = self
            .p
            .weights
            .load(&format!("{key}.weight"), self.gain, self.buf)?;
        let norm = Norm {
            eps: 1e-5,
            offset: 0.,
            layer: self.p.muse,
        };
        if self.p.muse {
            let bias = self.load(&format!("{key}.bias"))?;
            norm.apply_bias(self.g, self.p.d, n, x, Some(gain), Some(bias), out)
        } else {
            norm.apply(self.g, self.p.d, n, x, Some(gain), None, out)
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn mul(
        &mut self,
        name: &str,
        x: Span,
        y: Span,
        rows: usize,
        k: usize,
        n: usize,
        gelu: u32,
    ) -> Result<()> {
        let key = format!("{name}.weight");
        let data = self.load(&key)?;
        let m = Matrix {
            data,
            k,
            n,
            enc: self.p.weights.entries[&key].encoding,
        };
        project(self.g, m, x, self.pack, y, rows)?;
        let bias = if self.p.muse && name.starts_with("v.blk.") {
            self.load(&format!("{name}.bias"))?.into()
        } else {
            Argument::Buffer(0)
        };
        if gelu > 0 || self.p.muse && name.starts_with("v.blk.") {
            ensure!((rows * n).is_multiple_of(256));
            self.g.launch(
                c"aux_bias",
                rows * n / 256,
                256,
                &mut [y.into(), bias, (n as u32).into(), gelu.into()],
            )?;
        }
        Ok(())
    }
}
impl Gpu {
    pub(in crate::resident) fn inject_projected(
        &self,
        first: usize,
        rows: usize,
        h: usize,
        dst: Span,
    ) -> Result<()> {
        for image in &self.images {
            let begin = image.start.max(first);
            let end = (image.start + image.embedding.len() / h).min(first + rows);
            if end > begin {
                dst.floats((begin - first) * h, (end - begin) * h)
                    .upload(&image.embedding[(begin - image.start) * h..(end - image.start) * h])?;
            }
        }
        Ok(())
    }
}
