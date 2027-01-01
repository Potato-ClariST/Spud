//! Independent placement replay. No timing or tuning here. Capture logical
//! router IDs before the physical slot map, and the complete FP32 output.
use super::*;
use crate::resident::gpu::Refresh;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf};

#[test]
#[ignore = "requires gfx1201 and SPUD_MATRIX_CASE with an IQ4 plain plan and inputs"]
fn matrix_placement_replay() -> Result<()> {
    let source = PathBuf::from(env::var_os("SPUD_MATRIX_CASE").unwrap());
    let read = |name| -> Result<serde_json::Value> {
        Ok(serde_json::from_slice(&fs::read(source.join(name))?)?)
    };
    let cmd: Vec<String> = serde_json::from_value(read("plan.json")?["command"].take())?;
    let ids: Vec<u32> = serde_json::from_value(read("inputs.json")?["ids"]["story"].take())?;
    let matches = Cli::command().try_get_matches_from(cmd)?;
    let Command::Serve(options) = Cli::from_arg_matches(&matches)?.command else {
        anyhow::bail!("expected a plain serving plan");
    };
    let mut worker = Worker::load(options, matches.subcommand().unwrap().1)?;
    let rt = &mut worker.rt;
    ensure!(rt.routing.is_some() && rt.rolling_experts && ids.len() >= 64);
    let copy = Refresh::new()?;
    let mut expected = Vec::new();
    let mut heat = vec![vec![0_u32; 256]; 40];
    // Deliberately shift the heat distribution to exercise evictions,
    // refreshing old and new replicas and switching back to mapped reads.
    for (layer, row) in heat.iter_mut().enumerate() {
        // More hot experts than the 130 resident slots per layer.
        for i in 0..192 {
            row[(i * 11 + 17 * layer) % 256] = 1;
        }
    }
    // 0 control, 1 immediate, 2 async, 3-5 paced, 6 interrupted.
    let ways = rt.gpu.policy.matrix.read_ways;
    for mode in 0..if ways > 0 { 8 } else { 7 } {
        rt.recall()?;
        rt.window_cache = mode == 7;
        rt.cache_stats = residency::WindowStats::default();
        rt.cache.mutable().clear()?;
        let mut cursor = Cursor::START;
        rt.heat = Some(residency::Heat::new());
        let mut swaps = 0;
        let mut fills = 0;
        let mut pending = 0;
        let mut issued = 0;
        if mode > 0 {
            for (layer, row) in rt.weights.layers.iter_mut().zip(&heat) {
                let (moved, _) =
                    layer.place_for_decode(&rt.gpu, row, rt.pinned.batch.bytes(), Some(128))?;
                swaps += moved;
            }
            ensure!(swaps > 0);
            let initial = rt.lend(&heat, 128)?;
            ensure!(
                (initial.uploads() > 0 || initial.cache_slots > 0) && rt.loan.is_some(),
                "no host replicas"
            );
        }
        let mut logical = Sha256::new();
        let mut logits = Sha256::new();
        for (i, &token) in ids[..64].iter().enumerate() {
            if mode > 0 && i == 16 {
                let stream = (mode == 2).then_some(&copy);
                let budget = match mode {
                    3 | 6 => 32,
                    4 => 64,
                    5 => 128,
                    _ => 0,
                };
                fills += if budget > 0 {
                    rt.refresh_paced(128 - i, budget << 20)?
                } else {
                    rt.refresh_on(stream, 128 - i)?
                }
                .uploads();
                ensure!(mode == 7 || fills > 0);
            }
            if mode == 2 {
                pending += usize::from(rt.loan.as_mut().unwrap().publish(&copy)?);
            }
            if mode == 6 && i == 17 {
                let released = rt.loan.as_mut().unwrap().release_slots(true);
                ensure!(issued > 0 && issued < fills && released.is_empty());
                rt.recall()?;
            }
            if mode >= 3
                && let Some(loan) = &mut rt.loan
            {
                let n = loan.advance_paced(&rt.gpu)?;
                pending += usize::from(n > 0);
                issued += n;
            }
            let output = rt.step(&worker.pack, &mut cursor, token, true, None)?;
            ensure!(!output.is_empty() && output.iter().all(|v| v.is_finite()));
            let bits: Vec<_> = output.iter().map(|v| v.to_bits()).collect();
            let host = &mut rt.routing.as_mut().unwrap().0;
            let routes: Vec<u8> = host.bytes().as_chunks::<12>().0[..40]
                .iter()
                .flat_map(|row| row[4..].iter().copied())
                .collect();
            ensure!(
                routes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .all(|row| { row.iter().enumerate().all(|(j, id)| !row[..j].contains(id)) })
            );
            logical.update(&routes);
            for value in &bits {
                logits.update(value.to_le_bytes());
            }
            if mode == 0 {
                expected.push((routes, bits));
            } else {
                ensure!(expected[i].0 == routes, "router mismatch at {mode}/{i}");
                ensure!(expected[i].1 == bits, "logit mismatch at {mode}/{i}");
            }
        }
        if mode == 7 {
            ensure!(rt.cache_stats.hits > 0 && rt.cache_stats.fills > 0);
            eprintln!("READ_THROUGH {}", serde_json::to_string(&rt.cache_stats)?);
        }
        if (3..=5).contains(&mode) {
            ensure!(issued == fills && pending > 1);
        }
        eprintln!(
            "PLACEMENT {}",
            serde_json::json!({
                "mode":mode, "swaps":swaps, "fills":fills, "issued_paced":issued, "pending_steps":pending,
                "routes":hex::encode(logical.finalize()), "logits":hex::encode(logits.finalize()),
                "route_count":64*40*8, "logit_count":64*expected[0].1.len()
            })
        );
        for row in &mut heat {
            row.rotate_left(72);
        }
    }
    rt.recall()?;
    Ok(())
}

/// Measure residency directly. No throughput samples come from this test.
#[test]
#[ignore = "requires gfx1201 and an IQ4 plain SPUD_MATRIX_CASE"]
fn matrix_vram_sweep() -> Result<()> {
    use crate::resident::bandwidth::scan;
    let source = PathBuf::from(env::var_os("SPUD_MATRIX_CASE").unwrap());
    let mut plan: serde_json::Value = serde_json::from_slice(&fs::read(source.join("plan.json"))?)?;
    let mut args: Vec<String> = serde_json::from_value(plan["command"].take())?;
    let split = args.iter().position(|v| v == "--gpu-experts").unwrap() + 1;
    args.push("--packed-kv".into());
    let reference = scan::reference()?;
    let long = env::var_os("SPUD_MATRIX_SCAN_96K").is_some();
    if long {
        let ctx = args.iter().position(|v| v == "--ctx").unwrap() + 1;
        args[ctx] = "98304".to_owned();
    }
    // A larger KV reservation reduces safe capacity. Never attempt the
    // 5760 configuration that already showed displaced pages at 37K.
    let sizes: &[usize] = if long {
        &[5200, 5440]
    } else {
        &[5200, 5760, 5440]
    };
    for &experts in sizes {
        args[split] = experts.to_string();
        let matches = Cli::command().try_get_matches_from(&args)?;
        let Command::Serve(options) = Cli::from_arg_matches(&matches)?.command else {
            anyhow::bail!("expected a plain serving plan");
        };
        let mut worker = Worker::load(options, matches.subcommand().unwrap().1)?;
        let rt = &mut worker.rt;
        let mut cursor = Cursor::START;
        rt.cache.mutable().clear()?;
        for id in [760, 6511, 314, 9338, 369] {
            rt.step(&worker.pack, &mut cursor, id, true, None)?;
        }
        rt.recall()?;
        let readings = hip::readings()?;
        let scan = scan::allocations(rt, reference)?;
        eprintln!(
            "RESIDENCY {}",
            serde_json::json!({
                "ctx":rt.cache.ctx,"requested":experts,"actual":worker.gpu_experts,"gpu_bytes":rt.gpu.bytes,
                "local":readings.dxgi_used,"budget":readings.dxgi_budget,"scan":scan
            })
        );
    }
    Ok(())
}
