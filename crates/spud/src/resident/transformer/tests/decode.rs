use super::*;
use crate::resident::{bandwidth::scan, gpu::VerifyCosts};
use sha2::{Digest, Sha256};
use std::time::Instant;

fn probe_runtime(source: &Model) -> Result<Runtime> {
    let ctx = env::var("SPUD_PROBE_CTX").unwrap_or("262144".into());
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
    if !env::var("SPUD_BENCH_DECODE_SCAN").is_ok_and(|s| s == "1") {
        scan::regions(&rt.gpu, rt.work.gate)?;
    }
    VerifyCosts::install_prefill(&mut rt.gpu)?;
    Ok(rt)
}

fn logits_digest(rt: &Runtime, logits: &mut [u32]) -> Result<String> {
    rt.work.logits.read(logits)?;
    let mut sha = Sha256::new();
    for v in logits {
        sha.update(v.to_le_bytes());
    }
    Ok(hex::encode(sha.finalize()))
}

#[test]
#[ignore = "requires gfx1201 and SPUD_PPL_MODEL, reports fixed-token timings"]
fn dense_decode_costs() -> Result<()> {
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
    for n in [2048, 8192] {
        for chunk in ids[rt.position..n].chunks(rt.tile) {
            rt.forward(chunk, false, || false)?;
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
                    "prefix": n, "pos": pos, "token": token, "us": us, "warm": i < 8,
                    "input": ids[pos], "greedy": greedy, "sha": hash, "kernels": kernels
                })
            );
        }
    }
    Ok(())
}

// Follow the service's split before the final token. Synchronise separately
// for each tile and the journal so the costs cannot migrate into decode.
#[test]
#[ignore = "requires gfx1201, SPUD_PPL_MODEL and a JSON array of token arrays"]
fn dense_tile_costs() -> Result<()> {
    let source = Model::open(&PathBuf::from(env::var("SPUD_PPL_MODEL")?), false)?;
    let mut rt = probe_runtime(&source)?;
    let mut logits = vec![0u32; source.spec.vocab_size];
    let prompts: Vec<Vec<u32>> = serde_json::from_slice(&fs::read(env::var("SPUD_PROBE_IDS")?)?)?;
    ensure!(prompts.len() >= 2);
    for (i, ids) in prompts.iter().enumerate() {
        ensure!(ids.len() > 1 && ids.len() <= rt.ctx);
        rt.position = 0;
        let last = ids.len() - 1;
        let mut tiles = Vec::new();
        let mut checkpoint_us = 0.;
        for chunk in ids[..last].chunks(rt.tile).chain([&ids[last..]]) {
            let pos = rt.position;
            if pos == last {
                let start = Instant::now();
                rt.checkpoint()?;
                checkpoint_us = start.elapsed().as_secs_f64() * 1e6;
            }
            if i != 0 {
                rt.gpu
                    .diagnostics
                    .prefill_costs
                    .as_mut()
                    .unwrap()
                    .get_mut()
                    .begin(chunk.len());
            }
            let start = Instant::now();
            rt.forward(chunk, pos == last, || false)?;
            rt.gpu.sync()?;
            let us = start.elapsed().as_secs_f64() * 1e6;
            if i != 0 {
                let ops = rt
                    .gpu
                    .diagnostics
                    .prefill_costs
                    .as_mut()
                    .unwrap()
                    .get_mut()
                    .finish_fixed()?;
                tiles.push(serde_json::json!({"pos":pos, "n":chunk.len(), "us":us, "ops":ops}));
            }
        }
        let sha = logits_digest(&rt, &mut logits)?;
        eprintln!(
            "TILES {}",
            serde_json::json!({"i":i,"n":ids.len(),"tiles":tiles,
            "sha":sha,"checkpoint_us":checkpoint_us})
        );
    }
    Ok(())
}
