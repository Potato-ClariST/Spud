//! Trial-only optimizer. No profile writes, no HTTP endpoint. Reuse the
//! production admission check (full scan, head/scratch probe, greedy burst,
//! second scan) and rescan after the development workload.
use super::*;
use crate::{Cli, Command};
use clap::{CommandFactory, FromArgMatches};
use std::{env, fs, path::PathBuf};

fn eligible(health: &Health, floor: u64) -> bool {
    health.rejected.is_none()
        && health.slow_bytes == 0
        && health.min_gpu_gb_s.is_finite()
        && health.min_gpu_gb_s > 0.
        && health.min_dxgi_margin_mib >= floor.div_ceil(1 << 20)
        && health.decode_tps.is_some_and(|v| v.is_finite() && v > 0.)
}

#[test]
fn displaced_pages_and_missing_evidence_block_selection() {
    let mut h = Health::new(12, 1.);
    h.decode_tps = Some(1.);
    h.min_dxgi_margin_mib = 256;
    assert!(!eligible(&h, 256 << 20));
    h.min_gpu_gb_s = 350.;
    assert!(eligible(&h, 256 << 20));
    assert!(!eligible(&h, (256 << 20) + 1));
    h.slow_bytes = 1;
    assert!(!eligible(&h, 0));
    h.slow_bytes = 0;
    h.rejected = Some("output".into());
    assert!(!eligible(&h, 0));
}

#[test]
#[ignore = "requires gfx1201, SPUD_MATRIX_CASE and a fixed development plan"]
fn matrix_isolated_optimizer() -> Result<()> {
    let source = PathBuf::from(env::var_os("SPUD_MATRIX_CASE").context("development plan")?);
    let read =
        |name| -> Result<Value> { Ok(serde_json::from_slice(&fs::read(source.join(name))?)?) };
    let mut args: Vec<String> = serde_json::from_value(read("plan.json")?["command"].take())?;
    let mtp = args.iter().any(|a| a == "--mtp-2");
    ensure!(
        args.iter().any(|a| a == "--no-profile") && args.iter().any(|a| a == "--no-mtp") != mtp
    );
    let mode = if mtp { "mtp-2" } else { "off" };
    let ctx: usize = env::var("SPUD_MATRIX_CTX")?.parse()?;
    let counts: Vec<u32> = serde_json::from_str(&env::var("SPUD_MATRIX_COUNTS")?)?;
    ensure!(!counts.is_empty() && counts.windows(2).all(|v| v[0] < v[1]));
    let ix = |k| -> Result<usize> {
        Ok(args
            .iter()
            .position(|v| v == k)
            .context("missing argument")?
            + 1)
    };
    let split = ix("--gpu-experts")?;
    let context = ix("--ctx")?;
    args[context] = ctx.to_string();
    if env::var_os("SPUD_MATRIX_PACKED").is_some() {
        args.push("--packed-kv".into());
    }
    let floor = plan::MIN_GPU_MARGIN_MIB << 20;
    let reference = scan::reference()?;
    let mut chosen = None;
    let mut best = 0.;
    let mut expected = None;
    let mut sweep = placement::Schedule::new(counts.into_iter().map(u64::from).collect())?;
    let mut next = sweep.first();
    while let Some(count) = next {
        let before = placement::pressure()?;
        let mut live = None;
        let mut unit = 0;
        args[split] = count.to_string();
        let matches = Cli::command().try_get_matches_from(&args)?;
        let Command::Serve(options) = Cli::from_arg_matches(&matches)?.command else {
            bail!("expected a fixed serving plan");
        };
        let start = Instant::now();
        let mut health = Health::new(count, 0.);
        let mut samples = Vec::new();
        let mut reason;
        let loaded = Worker::load(options, matches.subcommand().unwrap().1);
        health.load_s = start.elapsed().as_secs_f64();
        match loaded {
            Ok(mut worker) => {
                ensure!(worker.gpu_experts == count as usize && worker.rt.cache.ctx == ctx);
                unit = worker
                    .pack
                    .inventory
                    .tensors
                    .iter()
                    .filter(|t| t.role == spud_format::graph::Role::Expert)
                    .map(|t| t.stored_bytes)
                    .sum::<u64>()
                    / worker.pack.spec.expert_count() as u64;
                reason = check(&mut worker, &mut health, reference, floor)?;
                if reason.is_none() {
                    let body = input(
                        &worker.model,
                        "Implement a bounded queue and explain wraparound. Include a worked example and a test.",
                        BURST,
                    );
                    for _ in 0..3 {
                        let (_, m) = turn(&mut worker, &body)?;
                        ensure!(
                            m["cached"] == 0
                                && m["generated"] == BURST
                                && m["speculation"] == mode
                                && (!mtp
                                    || (m["mtp"]["proposed"].as_u64().unwrap_or_default() > 0
                                        && m["mtp"]["verified_rows"].as_u64().unwrap_or_default()
                                            > 0))
                        );
                        let ids = m["tokens_sha256"]
                            .as_str()
                            .context("missing output digest")?;
                        ensure!(
                            expected.get_or_insert_with(|| ids.to_owned()) == ids,
                            "placement drift"
                        );
                        let margin = m["min_dxgi_margin"].as_u64().context("turn DXGI margin")?;
                        health.min_dxgi_margin_mib = health.min_dxgi_margin_mib.min(margin >> 20);
                        samples.push(m);
                        if margin < floor {
                            reason =
                                Some(("low margin during development turn".into(), floor - margin));
                            break;
                        }
                    }
                    if reason.is_none() {
                        reason = inspect(&mut worker, &mut health, reference, floor)?;
                    }
                }
                let now = placement::pressure()?;
                let need = placement::deficit(&now, floor);
                if reason.is_none() && need > 0 {
                    reason = Some(("late device pressure".to_owned(), need));
                }
                live = Some(now);
            }
            Err(e) => reason = Some(shortage(e, false)?),
        }
        let shortage = reason.as_ref().map_or(0, |r| r.1);
        health.rejected = reason.map(|r| r.0);
        let mut rates: Vec<f64> = samples
            .iter()
            .filter_map(|m| m["decode_tps"].as_f64())
            .filter(|v| v.is_finite() && *v > 0.)
            .collect();
        rates.sort_by(f64::total_cmp);
        let valid = rates.len() == 3 && eligible(&health, floor);
        if valid && rates[1] > best {
            best = rates[1];
            chosen = Some(count);
        }
        next = sweep.next(count, valid, shortage, unit)?;
        eprintln!(
            "OPTIMIZER {}",
            json!({"ctx":ctx, "mode":mode, "command":args, "reference_gb_s":reference,
            "min_margin_mib":floor>>20,"valid":valid, "health":health, "samples":samples,
            "next":next,"pressure_before":before,"pressure_loaded":live,"unit":unit,"shortfall":shortage,
            "elapsed_s":start.elapsed().as_secs_f64()})
        );
    }
    eprintln!(
        "SELECTION {}",
        json!({"ctx":ctx,"mode":mode,"experts":chosen,"median_decode_tps":best})
    );
    ensure!(chosen.is_some(), "no eligible isolated placement");
    Ok(())
}
