//! Paired per-token scores for the original and additional Rust windows.
use super::*;
use crate::resident::weights::quant::Hc;
use serde_json::json;

#[test]
#[ignore = "requires verified UD-IQ4_XS, gfx1201 and rust_controls.py inputs"]
fn rust_prefill_rows() -> Result<()> {
    let base = PathBuf::from(env::var("SPUD_QUALITY_DIR")?);
    let mut limits = replay_limits("rust", 262144, 3270, 4096)?;
    limits.kernels.gpu_prompt_groups = true;
    limits.kernels.packed_kv = true;
    let pack = Model::open(&limits.model, false)?;
    let gpu = Gpu::open()?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(gpu, &pack, &p, limits.ctx as usize, threads)?;
    ensure!(rt.cache.values == plan::KvValue::Q8 && rt.quantized && rt.gpu.policy.scan);
    let mut file = File::create(base.join("spud-rust.jsonl"))?;
    for line in fs::read_to_string(base.join("rust.txt"))?.lines() {
        let mut fields = line.split_whitespace();
        let name = fields.next().context("missing case")?;
        ensure!(fields.next() == Some("0") && fields.next() == Some("257"));
        let ids = fields
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(ids.len() == 257 && ids.iter().all(|&id| u64::from(id) < VOCAB));
        for (mode, scan, scalar) in [
            ("wmma", true, false),
            ("serial", false, false),
            ("wmma_scalar", true, true),
            ("serial_scalar", false, true),
        ] {
            rt.gpu.policy.scan = scan;
            rt.gpu.policy.scalar_attention = scalar;
            let mut rows = Vec::new();
            let total = quality::score_rows(&mut rt, &pack, &ids, None, |loss, logits| {
                rows.push((loss, crate::best(logits)));
            })?;
            run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
            let record = json!({"name":name,"mode":mode,"tokens":ids.len(),"ctx":rt.cache.ctx,
                "kv_k":limits.kv_k,"kv_v":rt.cache.values,"gpu_experts":p.gpu_experts,
                "tile":rt.tile,"prefill_nll":total,"rows":rows});
            writeln!(file, "{record}")?;
        }
        eprintln!("Scored {name}");
    }
    Ok(())
}

// At each boundary, optionally replace all residual streams with llama.cpp's
// FP32 values. The next layer then sees identical inputs, including every row
// used by recurrence/attention. The final replacement isolates the head.
#[test]
#[ignore = "requires stock_quality --trace-layers and the verified UD-IQ4_XS pack"]
fn rust_residuals() -> Result<()> {
    let base = PathBuf::from(env::var("SPUD_QUALITY_DIR")?);
    let mut limits = replay_limits("rust", 262144, 3270, 4096)?;
    limits.kernels.gpu_prompt_groups = true;
    limits.kernels.packed_kv = true;
    let pack = Model::open(&limits.model, false)?;
    let (p, threads) = plan::resident(&pack, &limits)?;
    let mut rt = Runtime::load(Gpu::open()?, &pack, &p, limits.ctx as usize, threads)?;
    ensure!(rt.cache.values == plan::KvValue::Q8 && rt.quantized && rt.gpu.policy.scan);
    let mut file = File::create(base.join("spud-layers.jsonl"))?;
    let mut reference = File::open(base.join("stock-layers.bin"))?;
    let mut bytes = vec![0u8; 256 * 8192 * 4];
    let mut actual = vec![0f32; 256 * 8192];
    for line in include_str!("../../../../../tests/fixtures/phase-e-rust.txt").lines() {
        let mut fields = line.split_whitespace();
        let name = fields.next().context("missing case")?;
        ensure!(fields.next() == Some("0") && fields.next() == Some("257"));
        let ids = fields
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(ids.len() == 257);
        for &id in &ids {
            let mut raw = [0; 4];
            reference.read_exact(&mut raw)?;
            ensure!(u32::from_le_bytes(raw) == id, "stock trace token mismatch");
        }
        let mut layers = Vec::new();
        for _ in 0..41 {
            reference.read_exact(&mut bytes)?;
            let layer: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            ensure!(layer.iter().all(|x| x.is_finite()));
            layers.push(layer);
        }
        let post_attention = layers.remove(23);
        let split = layer_23(
            &mut rt,
            &layers[22],
            &post_attention,
            &layers[23],
            &mut actual,
        )?;
        let mut head = None;
        for (mode, scan) in [("wmma", true), ("serial", false)] {
            rt.gpu.policy.scan = scan;
            for reset in [false, true] {
                let mut errors = Vec::new();
                let mut tap = |i: usize, streams: Span| {
                    ensure!(i == errors.len());
                    streams.read(&mut actual)?;
                    ensure!(actual.iter().all(|x| x.is_finite()));
                    errors.push(crate::relative(&layers[i], &actual));
                    if reset {
                        streams.upload(&layers[i])?;
                    }
                    Ok(())
                };
                let loss = quality::score_rows(&mut rt, &pack, &ids, Some(&mut tap), |_, _| {})?;
                ensure!(errors.len() == 40);
                if reset {
                    ensure!(
                        *head.get_or_insert(loss) == loss,
                        "same residual gave different head loss"
                    );
                }
                let row = json!({"name":name, "mode":mode, "reset":reset, "nll":loss,
                    "rel_l2":errors, "layer_23":split});
                writeln!(file, "{row}")?;
                run::guard(&hip::readings()?, limits.host_headroom_mib << 20)?;
            }
        }
    }
    ensure!(reference.read(&mut bytes[..1])? == 0);
    Ok(())
}

// Run the two halves independently on the reference streams to separate
// attention error from its effects on expert routing.
fn layer_23(
    rt: &mut Runtime,
    before: &[f32],
    after_attention: &[f32],
    after_ffn: &[f32],
    actual: &mut [f32],
) -> Result<[f64; 5]> {
    let n = 256;
    let [streams, code, input, output, work] = rt.buffers(n);
    let mut errors = [0.; 5];
    for (i, err) in errors.iter_mut().enumerate() {
        rt.cache.mutable().clear()?;
        rt.gpu.policy.scalar_attention = i == 1;
        rt.gpu.policy.gpu_prompt_groups = i < 3;
        let gpu = &rt.gpu;
        let op = Ops {
            gpu,
            layer: &rt.weights.layers[23],
            streams,
            code,
            input,
            output,
            work,
            pos: 0,
            n,
        };
        if i < 2 {
            streams.upload(before)?;
            let packed = op.read(Hc::Attention)?;
            op.sparse(5, &rt.cache, packed, false)?;
            operators::hc::inject(gpu, streams, code, output, n)?;
        } else {
            streams.upload(after_attention)?;
            let packed = op.read(Hc::Ffn)?;
            // Replay the same FFN with CPU grouping and then Q8_K host
            // overflow. Resident experts remain on the GPU in both cases.
            let (host, _) = op.moe(
                (packed, false),
                &mut rt.pinned,
                &rt.pool,
                rt.quantized,
                if i == 4 { None } else { rt.stream.as_mut() },
                None,
            )?;
            ensure!((host > 0) == (i == 4));
        }
        streams.read(actual)?;
        ensure!(actual.iter().all(|x| x.is_finite()));
        *err = crate::relative(if i < 2 { after_attention } else { after_ffn }, actual);
    }
    rt.gpu.policy.gpu_prompt_groups = true;
    Ok(errors)
}
