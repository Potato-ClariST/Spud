//! DFlash2 for direct targets. Checkpoint readers define the geometry and
//! map their own tensors and taps. Only verified target rows enter the ring.
use crate::ops::sample;
use crate::ops::{
    Matrix,
    act::{self, Op},
    embed,
    norm::Norm,
    rope::Rope,
};
use crate::resident::{Gpu, Span, auxiliary::project};
use anyhow::{Context, Result, ensure};
use spud_format::{PositionEncoding, TransformerLayer, layout::Encoding};
use std::collections::HashMap;
const TILE: usize = 128;
pub(in crate::resident) const MAX_GUESSES: usize = 8;

/// Limit verification to a contiguous prefix. A low first score gap
/// favors an ordinary target step, a second proposal needs two decisive
/// choices. Gaps are differences in selector scores, not probabilities.
fn confident_prefix(gaps: &[u32]) -> usize {
    let Some(&first) = gaps.first() else {
        return 0;
    };
    let first = f32::from_bits(first);
    if !first.is_finite() || first < 1.5 {
        return 0;
    }
    if first >= 2.
        && gaps.get(1).is_some_and(|&bits| {
            let gap = f32::from_bits(bits);
            gap.is_finite() && gap >= 2.
        })
    {
        2
    } else {
        1
    }
}

// Convert only a draft matrix, one whole number of GGML Q8_0 blocks per chunk.
// Source bytes are still checked against the independent checkpoint digest.
pub(in crate::resident) fn pack_q8(src: &[u8], dst: &mut [u8]) -> Result<()> {
    ensure!(src.len().is_multiple_of(64) && dst.len() == src.len() / 64 * 34);
    for (bytes, block) in src
        .as_chunks::<64>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<34>().0)
    {
        let mut values = [0f32; 32];
        let mut peak = 0f32;
        for (v, &raw) in values.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *v = f32::from_bits(u32::from(u16::from_le_bytes(raw)) << 16);
            ensure!(v.is_finite(), "non-finite draft weight");
            peak = peak.max(v.abs());
        }
        let d = peak / 127.;
        let scale = half::f16::from_f32(d);
        ensure!(scale.is_finite(), "unrepresentable Q8_0 scale");
        block[..2].copy_from_slice(&scale.to_le_bytes());
        let inv = if d > 0. { d.recip() } else { 0. };
        for (q, v) in block[2..].iter_mut().zip(values) {
            *q = (v * inv).round().clamp(-127., 127.) as i8 as u8;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(in crate::resident) struct Geometry {
    pub width: usize,
    pub ff: usize,
    pub layers: usize,
    pub vocab: usize,
    pub heads: usize,
    pub kv: usize,
    pub theta: f32,
    pub eps: f32,
    pub causal: bool,
    pub candidates: usize,
    pub block: usize,
    pub conv: usize,
    pub window: usize,
    /// An optional last, non-rotary layer keeps all committed positions.
    pub global: Option<usize>,
}
impl Geometry {
    fn history(self, i: usize) -> usize {
        if i + 1 == self.layers {
            self.global.unwrap_or(self.window)
        } else {
            self.window
        }
    }
    fn capture_rows(self, rows: usize) -> usize {
        if self.global.is_some() {
            rows
        } else {
            rows.min(self.window)
        }
    }
    fn ring(self, i: usize) -> usize {
        self.history(i) * 2 * self.kv * 128 * 4
    }
    fn rings(self) -> usize {
        (0..self.layers).map(|i| self.ring(i)).sum()
    }
    fn work(self, rows: usize, taps: usize) -> usize {
        let capture = self.capture_rows(rows) * taps * self.width * 4;
        (48 << 20).max(capture + (28 << 20))
    }
    pub fn bytes(self, rows: usize, taps: usize) -> usize {
        self.rings() + self.work(rows, taps)
    }
    fn norm(self) -> Norm {
        Norm {
            eps: self.eps,
            offset: 0.,
            layer: false,
        }
    }
    fn rope(self, i: usize) -> Rope {
        Rope {
            layer: TransformerLayer {
                heads: self.heads,
                kv: self.kv,
                dim: 128,
                rotary: 128,
                base: self.theta,
                scale: 1.,
                frequencies: false,
                tied_kv: false,
            },
            mode: if self.global.is_some() && i + 1 == self.layers {
                PositionEncoding::NoPe
            } else {
                PositionEncoding::NeoX
            },
            freq: None,
            scale: 1.,
            norm: Some(self.norm()),
            table: None,
        }
    }
}
pub(in crate::resident) struct Flash {
    shape: Geometry,
    pub(in crate::resident) guesses: usize,
    // Before the first proposal, wholly evicted tiles need no draft KV.
    pub(in crate::resident) prompt_end: usize,
    pub(in crate::resident) adaptive: bool,
    w: HashMap<String, Matrix>,
    taps: Vec<usize>,
    mask: u32,
    ring: Span,
    capture: Span,
    pack: Span,
    x: Span,
    norm: Span,
    mixed: Span,
    dyns: Span,
    q: Span,
    k: Span,
    v: Span,
    tmp: Span,
    up: Span,
    gate: Span,
    logits: Span,
    ids: Span,
}

mod capture;

impl Flash {
    fn ring(&self, i: usize) -> Span {
        self.ring.part(i * self.shape.ring(0), self.shape.ring(i))
    }
    fn project(&self, g: &Gpu, m: Matrix, x: Span, y: Span, n: usize) -> Result<()> {
        if self.shape.causal && m.enc == Encoding::BF16 && n < TILE {
            ensure!(
                n > 0
                    && m.k.is_multiple_of(128)
                    && m.n.is_multiple_of(4)
                    && x.size() >= 4 * n * m.k
                    && y.size() >= 4 * n * m.n
                    && m.data.size() >= 2 * m.n * m.k
            );
            return g.launch(
                c"dflash_mv",
                m.n / 4 * n.div_ceil(8),
                128,
                &mut [
                    m.data.into(),
                    x.into(),
                    y.into(),
                    (m.n as u32).into(),
                    (m.k as u32).into(),
                    (n as u32).into(),
                ],
            );
        }
        project(g, m, x, self.pack, y, n)
    }
    pub fn propose(
        &self,
        g: &Gpu,
        embedding: Matrix,
        head: Matrix,
        pos: usize,
        anchor: u32,
        (masks, compact): (usize, bool),
    ) -> Result<Vec<u32>> {
        let s = self.shape;
        ensure!((1..=self.guesses).contains(&masks) && (anchor as usize) < s.vocab);
        // Only a causal block can be cut short without changing earlier rows.
        let n = if s.causal { masks + 1 } else { s.block };
        let mut tokens = [self.mask; 16];
        tokens[0] = anchor;
        self.ids.upload(&tokens[..n])?;
        embed::lookup(g, embedding, self.ids, self.x, n)?;
        for i in 0..s.layers {
            self.noise(g, i, pos, n)?;
        }
        s.norm().apply(
            g,
            s.width,
            masks,
            self.x.floats(s.width, masks * s.width),
            Some(self.w["output_norm"].data),
            None,
            self.norm,
        )?;
        // The target continues to project every vocabulary row. Only
        // candidate IDs in the leading contiguous prefix enter the selector.
        let vocab = if compact {
            super::PREFIX.min(s.vocab)
        } else {
            s.vocab
        };
        let head = Matrix { n: vocab, ..head };
        project(g, head, self.norm, self.pack, self.logits, masks)?;
        if s.candidates == 1 {
            // A verified all-zero selector reduces to an independent argmax.
            for r in 0..masks {
                sample::queue(
                    g,
                    self.logits.floats(r * vocab, vocab),
                    self.pack,
                    self.ids.floats(r, 1),
                    sample::GREEDY,
                )?;
            }
        } else {
            self.select(g, anchor, masks, vocab)?;
        }
        // A 32-way selector publishes the gap to the runner-up alongside
        // each ID. This costs no extra fence and the full target still
        // samples every committed token.
        let with_scores = self.adaptive && s.candidates == 32;
        let mut out = vec![0u32; if with_scores { masks * 2 } else { masks }];
        self.ids.read(&mut out)?;
        // A bad selector result must not disappear under a confidence cut.
        ensure!(
            out[..masks].iter().all(|&v| (v as usize) < vocab),
            "invalid draft choice"
        );
        if with_scores {
            out.truncate(confident_prefix(&out[masks..]));
        }
        Ok(out)
    }
    fn select(&self, g: &Gpu, anchor: u32, masks: usize, vocab: usize) -> Result<()> {
        let s = self.shape;
        self.project(g, self.w["selector_hidden"], self.norm, self.tmp, masks)?;
        g.launch(
            if s.candidates == 32 {
                c"dflash_top32"
            } else {
                c"dflash_top16"
            },
            masks * 128,
            256,
            &mut [self.logits.into(), self.pack.into(), (vocab as u32).into()],
        )?;
        let [pred, succ] = ["selector_predecessor", "selector_successor"].map(|key| self.w[key]);
        let bf = pred.enc == Encoding::BF16 && succ.enc == Encoding::BF16;
        if bf && s.candidates == 16 {
            return super::select_bf16(
                g,
                [pred.data, succ.data],
                self.pack,
                self.tmp,
                self.ids,
                anchor,
                masks,
            );
        }
        let mut args = vec![
            self.pack.into(),
            self.tmp.into(),
            pred.data.into(),
            succ.data.into(),
            self.ids.into(),
            anchor.into(),
            (masks as u32).into(),
            (s.vocab as u32).into(),
        ];
        let kernel = if bf {
            c"dflash_select32"
        } else {
            for m in [pred, succ] {
                let (block, bytes) = m.enc.block();
                let kind = spud_format::capabilities::dense_type(m.enc)
                    .context("unreadable draft codebook")?;
                args.push(kind.into());
                args.push((block as u32).into());
                args.push((bytes as u32).into());
            }
            if s.candidates == 32 {
                c"dflash_select_any32"
            } else {
                c"dflash_select_any"
            }
        };
        g.launch(kernel, 1, 256, &mut args)
    }
    fn kv(&self, g: &Gpu, i: usize, x: Span, pos: usize, n: usize) -> Result<()> {
        for (key, dst) in [("k", self.k), ("v", self.v)] {
            self.project(g, self.w[&format!("blk.{i}.attn_{key}")], x, dst, n)?;
        }
        self.shape.rope(i).apply(
            g,
            self.k,
            self.shape.kv,
            pos,
            n,
            Some(self.w[&format!("blk.{i}.attn_k_norm")].data),
        )
    }
    pub fn commit(&self, g: &Gpu, pos: usize, rows: usize) -> Result<()> {
        let s = self.shape;
        if self.shape.global.is_none()
            && pos + rows <= self.prompt_end.saturating_sub(self.shape.window)
        {
            return Ok(());
        }
        let count = self.capture_rows(rows);
        let width = s.width * self.taps.len();
        for offset in (0..count).step_by(TILE) {
            let n = TILE.min(count - offset);
            let first = pos + rows - count + offset;
            self.project(
                g,
                self.w["fc"],
                self.capture.floats(offset * width, n * width),
                self.x,
                n,
            )?;
            s.norm().apply(
                g,
                s.width,
                n,
                self.x,
                Some(self.w["enc.output_norm"].data),
                None,
                self.norm,
            )?;
            for i in 0..s.layers {
                self.kv(g, i, self.norm, first, n)?;
                g.launch(
                    c"draft_kv",
                    n * s.kv / 2,
                    256,
                    &mut [
                        self.k.into(),
                        self.v.into(),
                        self.ring(i).into(),
                        (first as u32).into(),
                        (s.history(i) as u32).into(),
                        ((s.kv * 128) as u32).into(),
                    ],
                )?;
            }
        }
        Ok(())
    }
    fn noise(&self, g: &Gpu, i: usize, pos: usize, n: usize) -> Result<()> {
        let s = self.shape;
        let w = |name: &str| self.w[&format!("blk.{i}.{name}")];
        let mul = |name: &str, x, y| self.project(g, w(name), x, y, n);
        for op in ["attn", "ffn"] {
            s.norm().apply(
                g,
                s.width,
                n,
                self.x,
                Some(w(&format!("{op}_norm")).data),
                None,
                self.norm,
            )?;
            mul(&format!("{op}_conv_proj"), self.norm, self.dyns)?;
            let conv = |x: Span, out: Span, post: u32| {
                g.launch(
                    c"draft_conv",
                    n * s.width / 256,
                    256,
                    &mut [
                        x.into(),
                        w(&format!("{op}_conv_base")).data.into(),
                        self.dyns.into(),
                        out.into(),
                        post.into(),
                        (s.width as u32).into(),
                        (s.conv as u32).into(),
                    ],
                )
            };
            conv(self.norm, self.mixed, 0)?;
            if op == "attn" {
                mul("attn_q", self.mixed, self.q)?;
                self.kv(g, i, self.mixed, pos, n)?;
                s.rope(i)
                    .apply(g, self.q, s.heads, pos, n, Some(w("attn_q_norm").data))?;
                if s.causal {
                    ensure!(s.window == super::HISTORY);
                    super::causal_attention(
                        g,
                        [self.q, self.k, self.v],
                        self.ring(i),
                        self.tmp,
                        self.logits,
                        pos,
                        n,
                        true,
                    )?;
                } else {
                    // The final NoPE layer can have a full-context ring. Only a
                    // bounded set of partial vectors lives in the packing buffer.
                    let history = if s.global.is_some() && i + 1 == s.layers {
                        0
                    } else {
                        s.window
                    };
                    let size = if history == 0 {
                        pos + n
                    } else {
                        (pos + n).min(history + n)
                    };
                    let splits = size.div_ceil(128).clamp(1, 32);
                    ensure!(
                        n == 16
                            && (history == 0 || history.is_power_of_two())
                            && self.pack.size() >= 4 * 132 * splits * n * s.heads
                    );
                    launch!(
                        g,
                        c"draft_partial",
                        splits * s.heads,
                        128,
                        self.q,
                        self.k,
                        self.v,
                        self.ring(i),
                        self.pack,
                        pos as u32,
                        s.heads as u32,
                        history as u32,
                        splits as u32
                    );
                    launch!(
                        g,
                        c"draft_merge",
                        n * s.heads,
                        32,
                        self.pack,
                        self.tmp,
                        splits as u32
                    );
                }
                mul("attn_output", self.tmp, self.mixed)?;
            } else {
                mul("ffn_up", self.mixed, self.up)?;
                mul("ffn_gate", self.mixed, self.gate)?;
                act::apply(g, self.gate, n * s.ff, Op::SwiGlu(self.up))?;
                mul("ffn_down", self.gate, self.mixed)?;
            }
            conv(self.mixed, self.x, 1)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
