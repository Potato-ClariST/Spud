use super::*;
use crate::resident::gpu::VerifyCosts;
use sha2::{Digest, Sha256};
use std::time::Instant;

fn probe_runtime(source: &Model) -> Result<Runtime> {
    let ctx = env::var("SPUD_PROBE_CTX").unwrap_or("16384".into());
    let cap = env::var("SPUD_PROBE_CAP").unwrap_or("12700".into());
    let cmd = crate::Cli::try_parse_from([
        "spud",
        "plan",
        "--model",
        "input.gguf",
        "--ctx",
        &ctx,
        "--prefill-chunk",
        "1024",
        "--gpu-mib",
        &cap,
        "--host-headroom-mib",
        "2048",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
    ])?;
    let crate::Command::Plan(options) = cmd.command else {
        unreachable!()
    };
    let mut rt = Runtime::configured(source, ctx.parse()?, Some(&options.limits))?;
    rt.graph_enabled = false;
    rt.gpu.policy.prompt16 = true;
    VerifyCosts::install_prefill(&mut rt.gpu)?;
    Ok(rt)
}

fn logits_digest(rt: &Runtime, logits: &mut [u32]) -> Result<String> {
    rt.work.logits.read(logits)?;
    ensure!(logits.iter().all(|&x| f32::from_bits(x).is_finite()));
    let mut sha = Sha256::new();
    for v in logits {
        sha.update(v.to_le_bytes());
    }
    Ok(hex::encode(sha.finalize()))
}

#[test]
#[ignore = "requires gfx1201 and SPUD_PPL_MODEL, reports fixed-token timings"]
fn matrix_replay() -> Result<()> {
    let source = Model::open(&PathBuf::from(env::var("SPUD_PPL_MODEL")?), false)?;
    let mut rt = probe_runtime(&source)?;
    let ids: Vec<u32> = (0..8300).map(|i| 1000 + i * 7919 % 50000).collect();
    let mut logits = vec![0u32; source.spec.vocab_size];
    let draw = sample::Draw {
        temp: 0.7,
        top: 20,
        mass: 0.9,
        minimum: 0.,
        uniform: 0.75,
    };
    let bundles = env::var_os("SPUD_PROBE_BUNDLES").is_some();
    let modes = if bundles {
        [(true, true, true); 3]
    } else {
        [
            (false, false, false),
            (true, true, false),
            (true, true, true),
        ]
    };
    for (variant, (dot, stream, compact)) in modes.into_iter().enumerate() {
        let policy = &mut rt.gpu.policy.matrix;
        if bundles {
            policy.bundle = [0, 3, 4][variant];
        }
        policy.dot = dot;
        policy.rows = dot;
        policy.stream = stream;
        policy.compact = compact;
        policy.chain = compact;
        policy.merge = compact;
        policy.sample = compact;
        policy.pair = compact;
        policy.two = compact;
        rt.position = 0;
        // Replay overwrites every live prefix row. These kernels never read
        // past the cursor, including in a wrapped sliding window.
        // Keep the 2K/8K tile and single-token boundaries exactly as in
        // the original replay. Exercise the short merge independently.
        for n in [2048, 8192, 1024] {
            if n == 1024 {
                rt.position = 0;
            }
            for chunk in ids[rt.position..n].chunks(rt.tile.min(813)) {
                let timed = n == 2048 && chunk.len() == 813 && rt.position == 0;
                if timed {
                    rt.gpu
                        .diagnostics
                        .prefill_costs
                        .as_mut()
                        .unwrap()
                        .get_mut()
                        .begin(chunk.len());
                }
                rt.forward(chunk, false, || false)?;
                if timed {
                    let stamps = rt
                        .gpu
                        .diagnostics
                        .prefill_costs
                        .as_mut()
                        .unwrap()
                        .get_mut()
                        .finish_fixed()?;
                    eprintln!(
                        "TILE {}",
                        serde_json::json!({"variant":variant, "n":chunk.len(),"kernels":stamps})
                    );
                }
            }
            rt.gpu.sync()?;
            for i in 0..40 {
                let probe = i >= 32;
                if probe {
                    rt.gpu
                        .diagnostics
                        .prefill_costs
                        .as_mut()
                        .unwrap()
                        .get_mut()
                        .begin(1);
                }
                let pos = rt.position;
                let start = Instant::now();
                rt.forward(&ids[pos..=pos], true, || false)?;
                let greedy = i >= 36;
                let token = sample::pick(
                    &rt.gpu,
                    rt.work.logits,
                    rt.work.partial,
                    rt.work.ids,
                    if greedy { sample::GREEDY } else { draw },
                )?;
                let us = start.elapsed().as_secs_f64() * 1e6;
                let kernels = if probe {
                    rt.gpu
                        .diagnostics
                        .prefill_costs
                        .as_mut()
                        .unwrap()
                        .get_mut()
                        .finish_fixed()?
                } else {
                    vec![]
                };
                let mut hash = None;
                if greedy {
                    hash = Some(logits_digest(&rt, &mut logits)?);
                }
                eprintln!(
                    "STEP {}",
                    serde_json::json!({
                        "variant":variant,"prefix": n, "pos": pos, "token": token, "us": us, "warm": i < 8,
                        "input": ids[pos], "greedy": greedy, "sha": hash, "kernels": kernels
                    })
                );
            }
        }
    }
    Ok(())
}
