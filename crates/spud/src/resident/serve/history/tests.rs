use super::*;

#[test]
fn restart_can_use_decode_only_and_never_relearn_seeded_rows() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "spud-decode-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let spec = spud_format::families::qwen4::spec(spud_format::graph::Features {
        mtp: true,
        vision: false,
    });
    let key = [9; 32];
    let load = || -> Result<History> {
        Ok(History {
            prompt: Counts::load(&root.join("v1"), key, false, &spec)?,
            decoded: Some((
                Counts::load(&root.join("decode-v1"), key, false, &spec)?,
                16,
            )),
        })
    };
    let mut history = load()?;
    let mut heat = super::super::residency::Heat::for_model(&spec);
    history.begin(&mut heat);
    let mut packet = [0; 12];
    packet[4..].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);
    for _ in 0..32 {
        heat.decode(&[packet; 40], 1, 1);
    }
    history.finish(Some(&mut heat));
    let mut h = load()?;
    assert_eq!(h.startup_counts()[9], 32);
    assert_eq!(h.counts()[9], 0);
    let scores = h.blend(vec![vec![1; 256]; 40]);
    assert_eq!(scores[2][9], 16 * 256 + 1);
    assert_eq!(scores[2][0], 1);
    h.begin(&mut heat);
    h.finish(Some(&mut heat));
    assert_eq!(load()?.startup_counts()[9], 32);
    h.record(&vec![vec![5; 256]; 40])?;
    assert_eq!(load()?.startup_counts()[9], 5);
    for folder in ["v1", "decode-v1"] {
        Counts::load(&root.join(folder), key, true, &spec)?;
        std::fs::remove_dir(root.join(folder))?;
    }
    std::fs::remove_dir(root)?;
    Ok(())
}

#[test]
#[ignore = "requires gfx1201, a verified test model and isolated restart fixture"]
fn direct_preload_survives_retry_and_workspace_reset() -> Result<()> {
    use super::super::{Reply, bench, tests::elastic_worker};
    use anyhow::ensure;
    use std::time::Instant;
    let temporary = std::env::var("SPUD_TEST_HISTORY_ROOT")?;
    ensure!(temporary == std::env::var("LOCALAPPDATA")? && temporary.ends_with("private-restart"));
    let mut worker = elastic_worker(&[
        "--mtp-2",
        "--rolling-experts",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--gpu-prompt-groups",
        "--expert-history",
        "--preload-experts",
        "--preload-parallel",
        "--preload-decode-rows",
        "384",
    ])?;
    ensure!(worker.startup_placement && worker.rt.weights.layers.iter().any(|l| l.slots.is_some()));
    let task = serde_json::json!({"model":"spud","max_tokens":16,"temperature":0,
        "reasoning_effort":"off","messages":[{"role":"user","content":"Count the integers from one to forty. Write one per line."}]});
    let (first, cold) = bench::turn(&mut worker, &task)?;
    ensure!(cold["cached"] == 0 && cold["swaps"] == 0 && worker.reusable_placement);
    let mut request = serde_json::from_value(task.clone())?;
    let (prompt, limit, stops) = worker.prepare(&mut request)?;
    let (retry, hit) = Reply::benchmark(&request, |reply| {
        worker.generate(&request, reply, prompt, limit, stops, (Instant::now(), 0.))
    })?;
    ensure!(hit["cached"].as_u64().unwrap() > 0 && hit["swaps"] == 0);
    ensure!(first["choices"] == retry["choices"]);
    worker.switch_workspace(Some(77));
    let (reset, fresh) = bench::turn(&mut worker, &task)?;
    ensure!(fresh["cached"] == 0 && first["choices"] == reset["choices"]);
    ensure!(worker.rt.weights.layers.iter().all(|l| l.slots.is_none()));
    Ok(())
}
