//! Every encoding and mixed triple through the Qwen4 dispatch, against
//! `spud_reference::quant::block` with FP32 activations.
use super::*;
use crate::resident::operators::tests::formats::{FORMATS, fixture};

const EXPERTS: usize = 8;
const TOKENS: usize = 8;
mod projections;
// Q8_1 activations keep seven bits per value, so an error of a dot product
// is relative to the norms of its operands. The operator tests check the
// exact arithmetic. Here a wrong stride, layout or row must stand out.
const DENSE: f64 = 1e-3;
const EXPERT: f64 = 0.03;

const MIXED: &[[Encoding; 3]] = &[
    // Triples of the published IQ3_XXS files.
    [IQ3_XXS, IQ3_XXS, IQ3_S],
    [IQ3_S, IQ3_S, IQ4_XS],
    [IQ2_XXS, IQ2_XXS, IQ3_S],
    [IQ2_XS, IQ2_XS, IQ2_S],
    [IQ1_M, IQ1_M, IQ2_XXS],
    // Gate and up differ in block size, activation layout or both.
    [IQ3_XXS, Q3_K, Q4_K],
    [Q2_K, IQ1_S, MXFP4],
    [BF16, NVFP4, Q8_0],
    [Q4_K, Q8_K, IQ1_M],
    [Q8_0, Q4_0, F16],
    [IQ1_S, Q2_K, Q2_K],
    [Q6_K, IQ4_XS, Q5_K],
    [Q4_1, Q5_1, F32],
    [Q5_0, IQ4_NL, Q4_K],
    // Rotate each low-bit encoding through gate, up and down.
    #[cfg(feature = "matrix-trial")]
    [Q1_0, Q2_0, TQ1_0],
    #[cfg(feature = "matrix-trial")]
    [Q2_0, TQ1_0, TQ2_0],
    #[cfg(feature = "matrix-trial")]
    [TQ1_0, TQ2_0, Q1_0],
    #[cfg(feature = "matrix-trial")]
    [TQ2_0, Q1_0, Q2_0],
];

#[test]
fn universal_mixed_formats_cover_every_encoding() {
    for enc in FORMATS {
        assert!(MIXED.iter().any(|triple| triple.contains(&enc)), "{enc:?}");
    }
    for triple in MIXED {
        assert!(triple.iter().all(|e| FORMATS.contains(e)), "{triple:?}");
    }
}

struct Store {
    enc: Encoding,
    data: Span,
    values: Vec<f32>,
}

fn store(g: &mut Gpu, enc: Encoding) -> Result<Store> {
    let (raw, values) = fixture(enc, 2048, 512 * EXPERTS)?;
    let data = g.alloc(raw.len())?;
    data.upload(&raw)?;
    Ok(Store { enc, data, values })
}

impl Store {
    fn matrix(&self, name: &str, dims: &[usize], role: Role) -> Result<Matrix> {
        let dims: Vec<_> = dims.iter().map(|&n| n as u64).collect();
        let stored_bytes = self.enc.bytes(&dims)?;
        let tensor = Tensor {
            name: name.into(),
            stored_bytes,
            dims,
            role,
            encoding: self.enc,
            layout: spud_format::layout::Layout::BlockLe,
            source: 0,
            offset: 0,
            sha256: String::new(),
        };
        let data = self.data.part(0, stored_bytes as usize);
        Ok(Matrix::view(
            &tensor,
            name,
            super::super::kind(&tensor)?,
            data,
            true,
        ))
    }
}

fn dot(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|row| {
            row.iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>() as f32
        })
        .collect()
}

// Rows between -1 and 1. The nonzero mean avoids cancellation against the
// offset encodings.
fn inputs(n: usize, scale: f32) -> Vec<f32> {
    (0..n * 2048)
        .map(|i| {
            let i = i % (TOKENS * 2048);
            (((i * 37 + i / 2048 * 77) % 217) as f32 / 109. - 0.95) * scale
        })
        .collect()
}

fn hidden(w: [&[f32]; 3], id: usize, x: &[f32]) -> Vec<f32> {
    let size = 2048 * 512;
    let part = |i: usize| &w[i][id * size..(id + 1) * size];
    dot(part(0), x)
        .into_iter()
        .zip(dot(part(1), x))
        .map(|(g, u)| g / (1. + (-g).exp()) * u)
        .collect()
}

fn expert(w: [&[f32]; 3], id: usize, x: &[f32]) -> Vec<f32> {
    let size = 2048 * 512;
    dot(&w[2][id * size..(id + 1) * size], &hidden(w, id, x))
}

// Q8_1 blocks hold FP16 scales and sums. Pick the largest inputs whose SwiGLU
// outputs keep the sums finite, so that no scale becomes subnormal either.
fn scaled(w: [&[f32]; 3]) -> Vec<f32> {
    (0..16)
        .map(|shift| inputs(TOKENS, 0.5f32.powi(shift)))
        .find(|x| {
            let peak = |id| {
                hidden(w, id, &x[..2048])
                    .into_iter()
                    .map(f32::abs)
                    .fold(0., f32::max)
            };
            (0..EXPERTS).all(|id| peak(id) < 256.)
        })
        .unwrap()
}

fn bits(span: Span, n: usize) -> Result<Vec<u32>> {
    let mut data = vec![0u32; n];
    span.read(&mut data)?;
    Ok(data)
}

fn check(name: &str, expected: &[f32], got: &[u32]) -> Result<f64> {
    let got: Vec<_> = got.iter().map(|&v| f32::from_bits(v)).collect();
    let error = crate::relative(expected, &got);
    ensure!(
        error < EXPERT && expected.iter().any(|&v| v != 0.),
        "{name}: relative L2 {error}"
    );
    Ok(error)
}

fn check_dense(name: &str, rows: &[f32], xs: &[&[f32]], got: &[u32]) -> Result<f64> {
    let norm = |v: &[f32]| v.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    let cols = xs[0].len();
    let rows: Vec<_> = rows.chunks_exact(cols).map(|w| (w, norm(w))).collect();
    let (mut error, mut scale) = (0f64, 0f64);
    for (x, y) in xs.iter().zip(got.chunks_exact(rows.len())) {
        let size = norm(x);
        for ((w, weight), &y) in rows.iter().zip(y) {
            error += f64::from(dot(w, x)[0] - f32::from_bits(y)).powi(2);
            scale += weight * size;
        }
    }
    let error = (error / scale).sqrt();
    ensure!(error < DENSE, "{name}: error {error} of the operand norms");
    Ok(error)
}

// Check the symbols recorded after successful HIP submissions. A fallback,
// an extra launch or a missing half of a mixed pair must fail independently
// of how closely the returned values match the reference.
fn check_fp16_launches(layout: ExpertLayout, costs: &serde_json::Value) -> Result<()> {
    let suffix = |enc| match enc {
        Q4_K => "q4".to_owned(),
        Q5_K => "q5".to_owned(),
        Q6_K => "q6".to_owned(),
        IQ4_XS => "iq4".to_owned(),
        _ => format!(
            "any_{}",
            spud_format::capabilities::dense_type(enc).unwrap()
        ),
    };
    let mut expected = vec![
        "p16_pack_pairs".to_owned(),
        format!("p16_down_{}", suffix(layout.down)),
    ];
    if layout.gate == layout.up {
        expected.push(format!("p16_gate_up_{}", suffix(layout.gate)));
    } else {
        expected.push(format!("p16_expert_{}", suffix(layout.gate)));
        expected.push(format!("p16_expert_{}", suffix(layout.up)));
        expected.push("p16_swiglu".to_owned());
    }
    let mut actual = Vec::new();
    for group in costs
        .as_object()
        .context("missing submission groups")?
        .values()
    {
        for (name, metric) in group["kernels"]
            .as_object()
            .context("missing kernel names")?
        {
            ensure!(metric["launches"] == 1, "{layout:?} {name} {metric}");
            actual.push(name.clone());
        }
    }
    actual.sort_unstable();
    expected.sort_unstable();
    ensure!(
        actual == expected,
        "{layout:?} expected {expected:?}, got {actual:?}"
    );
    Ok(())
}

#[test]
fn universal_fp16_launches_reject_fallback() -> Result<()> {
    let layout = ExpertLayout::new(IQ3_XXS, IQ3_XXS, IQ3_S)?;
    let mut costs = serde_json::json!({
        "activation_pack": {"kernels": {"p16_pack_pairs": {"launches": 1}}},
        "quantized_matmul": {"kernels": {
            "p16_gate_up_any_10": {"launches": 1},
            "p16_down_any_12": {"launches": 1},
        }},
    });
    check_fp16_launches(layout, &costs)?;
    costs["quantized_matmul"]["kernels"]["p16_down_any_12"]["launches"] = 2.into();
    assert!(check_fp16_launches(layout, &costs).is_err());
    costs["quantized_matmul"]["kernels"] = serde_json::json!({
        "p16_gate_up_any_10": {"launches": 1},
        "mmq_iq3_64": {"launches": 1},
    });
    assert!(check_fp16_launches(layout, &costs).is_err());
    Ok(())
}

fn fp16_rows(
    g: &mut Gpu,
    layout: ExpertLayout,
    weights: [Span; 3],
    input: Span,
    routes: &[u32],
    work: Span,
    out: Span,
) -> Result<Vec<f32>> {
    let tokens = input.size() / (2048 * 4);
    // The FP16 operand exceeds the guarded Q8_1 allocation at 130 tokens.
    // Keep the descriptors and any separate gate/up rows beyond that operand.
    let bytes = bytes16(tokens, 2048);
    let operand = work.part(0, bytes);
    let work = work.part(bytes, work.size() - bytes);
    // The exact exchange size selects the FP16 down projection used by mix_half.
    let out = out.part(0, bytes16(routes.len(), 2048));
    g.policy.prompt16 = true;
    g.diagnostics.submissions = Some(Default::default());
    let packed = pack_tokens(g, layout, input, operand)?;
    ensure!(
        half_tokens(packed, tokens),
        "{layout:?} missed the FP16 operand"
    );
    experts_packed(
        g,
        layout,
        weights,
        (input, packed),
        work,
        out,
        Routes::Prompt(routes),
    )?;
    g.sync()?;
    g.policy.prompt16 = false;
    let costs = serde_json::to_value(g.diagnostics.submissions.take().unwrap().into_inner())?;
    check_fp16_launches(layout, &costs)?;
    // Each packed pair of halves carries the 1/16 operand scale.
    Ok(bits(out, out.size() / 4)?
        .into_iter()
        .flat_map(|word| [word as u16, (word >> 16) as u16])
        .map(|v| half::f16::from_bits(v).to_f32() * 16.)
        .collect())
}

fn triple(g: &mut Gpu, w: [&Store; 3], scratch: [Span; 4]) -> Result<[f64; 3]> {
    let [batch, order, work, out] = scratch;
    let layout = ExpertLayout::new(w[0].enc, w[1].enc, w[2].enc)?;
    let strides = layout.strides();
    let label = format!("{:?}/{:?}/{:?}", w[0].enc, w[1].enc, w[2].enc);
    let values = w.map(|s| s.values.as_slice());
    let x = scaled(values);
    for (row, x) in (0..130).zip(x.as_chunks::<2048>().0.iter().cycle()) {
        batch.floats(row * 2048, 2048).upload(x)?;
    }
    let reference: Vec<Vec<Vec<f32>>> = {
        use rayon::prelude::*;
        x.as_chunks::<2048>()
            .0
            .par_iter()
            .map(|x| (0..EXPERTS).map(|id| expert(values, id, x)).collect())
            .collect()
    };
    let tables = g.alloc(3 * 256 * 8)?;
    let mut bases = vec![0u64; 3 * 256];
    for (m, stride) in strides.into_iter().enumerate() {
        for id in 0..EXPERTS {
            bases[m * 256 + id] = w[m].data.part(id * stride, stride).into();
        }
    }
    tables.upload(&bases)?;
    // Each half of the experts stands in for one memory tier.
    let half = |k: usize| -> [Span; 3] {
        std::array::from_fn(|m| {
            w[m].data
                .part(k * EXPERTS / 2 * strides[m], EXPERTS / 2 * strides[m])
        })
    };
    let tiers = DeviceExperts {
        layout,
        shared: std::array::from_fn(|m| w[m].data.part(0, strides[m])),
        shared_types: w.map(|s| s.enc),
        vram: half(0),
        mapped: half(1),
        first: EXPERTS / 2,
        slots: order.part(0, 0),
        tables: None,
        window_cache: None,
    };
    let loan = DeviceExperts {
        tables: Some(std::array::from_fn(|m| tables.part(m * 2048, 2048))),
        ..tiers
    };
    let ids: Vec<u32> = (0..TOKENS * 16)
        .map(|i| ((i / 16 * 3 + i % 8) % EXPERTS) as u32)
        .collect();
    order.upload(&ids)?;
    let row = 9 * 2048;
    // No projection may survive from the path before.
    let scratch = [g.quant.unwrap(), work, out];
    let wipe = || scratch.iter().try_for_each(|s| s.clear());
    let mut serial = Vec::new();
    let mut expected = Vec::new();
    for t in 0..TOKENS {
        wipe()?;
        let q = pack(g, batch.floats(t * 2048, 2048), 2048, 2048, 1, 0, None)?;
        tiers.run(g, order.floats(t * 16, 16), q, out)?;
        let direct = bits(out, row)?;
        wipe()?;
        let q = pack(g, batch.floats(t * 2048, 2048), 2048, 2048, 1, 0, None)?;
        loan.run(g, order.floats(t * 16, 16), q, out)?;
        ensure!(bits(out, row)? == direct, "{label}: loan and tier differ");
        serial.extend(direct);
        expected.extend_from_slice(&reference[t][0]);
        for &id in &ids[t * 16..t * 16 + 8] {
            expected.extend_from_slice(&reference[t][id as usize]);
        }
    }
    for n in 2..=TOKENS {
        wipe()?;
        let q = pack(g, batch, 2048, 2048, n, 0, None)?;
        loan.run(g, order.floats(0, n * 16), q, out)?;
        ensure!(
            bits(out, n * row)? == serial[..n * row],
            "{label}: window of {n} differs"
        );
    }
    // The draft block keeps every expert in VRAM.
    let mut block = Layer::default();
    for (part, store) in ["gate", "up", "down"].into_iter().zip(w) {
        let (cols, rows) = if part == "down" {
            (512, 2048)
        } else {
            (2048, 512)
        };
        for (name, dims) in [
            (format!("ffn_{part}_shexp.weight"), &[cols, rows][..]),
            (format!("ffn_{part}_exps.weight"), &[cols, rows, EXPERTS]),
        ] {
            let matrix = store.matrix(&name, dims, Role::Mtp)?;
            block.device.insert(name, matrix);
        }
    }
    wipe()?;
    block.draft_any(g, batch.floats(0, 2048), order.floats(0, 16), out)?;
    ensure!(bits(out, row)? == serial[..row], "{label}: draft differs");
    let decode = check(&format!("{label} decode"), &expected, &serial)?;
    let mut prompt = 0f64;
    let mut fp16 = None;
    for (tokens, wide) in [(3, true), (130, true), (130, false)] {
        g.policy.wide_experts = wide;
        let input = batch.floats(0, tokens * 2048);
        let mut routes = Vec::new();
        let mut expected = Vec::new();
        for pair in 0..EXPERTS * tokens {
            let (id, t) = (pair / tokens, pair % tokens);
            if (t + id) % 5 != 0 {
                routes.push((t << 8 | id) as u32);
                expected.extend_from_slice(&reference[t % TOKENS][id]);
            }
        }
        wipe()?;
        let packed = work.part(0, token_bytes(tokens));
        let packed = if tokens > 3 {
            pack_tokens(g, layout, input, packed)?
        } else {
            None
        };
        let q8_work = work.part(token_bytes(130), work.size() - token_bytes(130));
        let weights = w.map(|s| s.data);
        let mode = Routes::Prompt(&routes);
        experts_packed(g, layout, weights, (input, packed), q8_work, out, mode)?;
        let got = bits(out, expected.len())?;
        prompt = prompt.max(check(&format!("{label} prompt {tokens}"), &expected, &got)?);
        if tokens == 130 && wide {
            wipe()?;
            let got = fp16_rows(g, layout, weights, input, &routes, work, out)?;
            ensure!(got.len() == expected.len() && got.iter().all(|v| v.is_finite()));
            let error = crate::relative(&expected, &got);
            // Same down-projection tolerance as device_routed_fp16_path.
            ensure!(error < 6e-3, "{label} FP16 prompt relative L2 {error}");
            fp16 = Some(error);
        }
    }
    Ok([decode, prompt, fp16.context("missing FP16 prompt")?])
}

fn dense(g: &mut Gpu, w: &Store, batch: Span, out: Span) -> Result<f64> {
    let mut worst = 0f64;
    for (name, cols, rows) in [
        ("attn_q.weight", 2048, 512),
        ("hc_ffn_down_inject.weight", 8192, 260),
        ("hc_ffn_up.weight", 256, 8192),
    ] {
        let mut layer = Layer::default();
        layer
            .device
            .insert(name.into(), w.matrix(name, &[cols, rows], Role::Decoder)?);
        let pitch = if cols == 256 { 260 } else { cols };
        let count = if cols == 8192 { 32 } else { 40 };
        let x = inputs(130, 1.);
        batch.upload(&x)?;
        let xs: Vec<_> = (0..count)
            .map(|t| &x[t * pitch..t * pitch + cols])
            .collect();
        let values = &w.values[..cols * rows];
        layer.mm(g, name, batch, out, count)?;
        let label = format!("{:?} {name}", w.enc);
        worst = worst.max(check_dense(&label, values, &xs, &bits(out, count * rows)?)?);
        let mut serial = Vec::new();
        for t in 0..4 {
            layer.mm(g, name, batch.floats(t * pitch, cols), out, 1)?;
            serial.extend(bits(out, rows)?);
        }
        worst = worst.max(check_dense(&label, values, &xs[..4], &serial)?);
        let m = &layer.device[name];
        if matches!(m.blocks, Some(BlockKernel::Quant)) {
            let q = m.dense_input(g, batch, pitch, 4, 0)?;
            m.packed_mv(g, q, out, 4)?;
            ensure!(bits(out, 4 * rows)? == serial, "{label}: window differs");
        }
    }
    Ok(worst)
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_universal_encodings() -> Result<()> {
    let mut g = Gpu::open()?;
    g.quant = Some(g.alloc(16 << 20)?);
    let stores = FORMATS
        .into_iter()
        .map(|enc| store(&mut g, enc))
        .collect::<Result<Vec<_>>>()?;
    let batch = g.alloc(130 * 2048 * 4)?;
    let scratch = [
        batch,
        g.alloc(TOKENS * 64)?,
        g.alloc(16 << 20)?,
        g.alloc(8 * 130 * 2048 * 4)?,
    ];
    let find = |enc| stores.iter().find(|s| s.enc == enc).unwrap();
    for w in &stores {
        let dense = dense(&mut g, w, batch, scratch[3])?;
        let [decode, prompt, fp16] = triple(&mut g, [w; 3], scratch)?;
        eprintln!(
            "{:?} dense={dense:.2e} decode={decode:.2e} prompt={prompt:.2e} fp16={fp16:.2e}",
            w.enc
        );
    }
    for encodings in MIXED {
        let [decode, prompt, fp16] = triple(&mut g, encodings.map(find), scratch)?;
        eprintln!("{encodings:?} decode={decode:.2e} prompt={prompt:.2e} fp16={fp16:.2e}");
    }
    Ok(())
}

// Routed experts need packed rows even when the hyper-connection matrices
// have no fused path. Single-token decode used to return none.
#[test]
#[ignore = "requires native gfx1201"]
fn device_fused_decode_accepts_any_hc_encoding() -> Result<()> {
    use crate::resident::Ops;
    let mut g = Gpu::open()?;
    g.quant = Some(g.alloc(16 << 20)?);
    let gain = g.alloc(8192 * 4)?;
    gain.upload(&[1f32; 8192])?;
    let streams = g.alloc(8192 * 4)?;
    let [code, input, output] = [g.alloc(260 * 4)?, g.alloc(2048 * 4)?, g.alloc(2048 * 4)?];
    let work = g.alloc(16384 * 4)?;
    output.upload(&inputs(1, 0.5))?;
    for (down, up) in [
        (Q8_0, Q6_K),
        (Q8_0, Q8_0),
        (BF16, BF16),
        (Q4_K, Q4_K),
        (Q8_0, BF16),
        (IQ3_XXS, Q8_0),
        (F32, IQ1_M),
    ] {
        let mut layer = Layer::default();
        let (down, up) = (store(&mut g, down)?, store(&mut g, up)?);
        let one = Store {
            enc: F32,
            data: gain,
            values: Vec::new(),
        };
        for sub in [Hc::Attention, Hc::Ffn] {
            let [g, d, u] = sub.weights();
            for (name, w, dims) in [
                (g, &one, &[8192][..]),
                (d, &down, &[8192, 260]),
                (u, &up, &[256, 8192]),
            ] {
                let matrix = w.matrix(name, dims, Role::Decoder)?;
                layer.device.insert(name.into(), matrix);
            }
        }
        let label = format!("{:?}/{:?}", down.enc, up.enc);
        for sub in [Hc::Attention, Hc::Ffn] {
            for inject in [false, true] {
                let mut results = Vec::new();
                for fused in [true, false] {
                    g.policy.fused_decode = fused;
                    streams.upload(&inputs(4, 1.))?;
                    code.upload(&inputs(1, 0.25)[..260])?;
                    let op = Ops {
                        gpu: &g,
                        layer: &layer,
                        streams,
                        code,
                        input,
                        output,
                        work,
                        pos: 0,
                        n: 1,
                    };
                    let packed = op.read_tiled(sub, inject)?;
                    ensure!(packed.is_some() == fused, "{label}: packed rows");
                    let rows = bits(input, 2048)?;
                    if let Some(q) = packed {
                        let got = bits(q, 64 * 9)?;
                        let q = pack(&g, input, 2048, 2048, 1, 0, None)?;
                        ensure!(bits(q, 64 * 9)? == got, "{label}: packed values");
                    }
                    results.push(rows);
                }
                ensure!(results[0] == results[1], "{label}: fused input differs");
                let values = results[0].iter().map(|&v| f32::from_bits(v));
                ensure!(values.clone().all(f32::is_finite) && values.clone().any(|v| v != 0.));
            }
        }
    }
    Ok(())
}

// A nonfinite activation must reach the output, not become a finite value.
#[test]
#[ignore = "requires native gfx1201"]
fn device_nonfinite_inputs_reach_prompt_outputs() -> Result<()> {
    let mut g = Gpu::open()?;
    g.quant = Some(g.alloc(16 << 20)?);
    let (name, rows, n) = ("attn_q.weight", 512, 40);
    let batch = g.alloc(n * 2048 * 4)?;
    let out = g.alloc(n * rows * 4)?;
    for enc in [Q2_K, Q4_K, Q8_0] {
        let w = store(&mut g, enc)?;
        let mut layer = Layer::default();
        let matrix = w.matrix(name, &[2048, rows], Role::Decoder)?;
        layer.device.insert(name.into(), matrix);
        batch.upload(&inputs(n, 1.))?;
        layer.mm(&g, name, batch, out, n)?;
        let clean = bits(out, n * rows)?;
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in [0, 69, 2047] {
                let mut x = inputs(n, 1.);
                x[7 * 2048 + at] = bad;
                batch.upload(&x)?;
                layer.mm(&g, name, batch, out, n)?;
                let got = bits(out, n * rows)?;
                for (t, (a, b)) in got.chunks(rows).zip(clean.chunks(rows)).enumerate() {
                    if t == 7 {
                        let lost = a.iter().filter(|&&v| f32::from_bits(v).is_finite()).count();
                        ensure!(lost == 0, "{enc:?} {bad} at {at}: {lost} finite outputs");
                    } else {
                        ensure!(a == b, "{enc:?} {bad} at {at}: row {t} changed");
                    }
                }
            }
        }
    }
    Ok(())
}
