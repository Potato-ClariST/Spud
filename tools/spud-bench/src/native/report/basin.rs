use super::*;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
pub(super) fn run(dirs: &[PathBuf]) -> Result<Value> {
    let mut seen = HashSet::new();
    let mut refs = HashMap::new();
    let mut prompts = HashMap::new();
    let mut rows = vec![];
    let mut binary = None;
    let mut offset = 0;
    for dir in dirs {
        let before = rows.len();
        let mut files = fs::read_dir(dir)?
            .map(|p| p.map(|p| p.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        files.sort();
        let mut next = offset;
        for file in files
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "jsonl"))
        {
            for line in BufReader::new(File::open(file)?).lines() {
                let item: Value = serde_json::from_str(line?.trim_start_matches('\u{feff}'))?;
                let n = number(&item, "input")?;
                let round = number(&item, "round")?;
                let mode = item["mode"].as_str().context("missing mode")?;
                let trial = round.checked_add(offset).context("invalid trial")?;
                next = next.max(trial);
                ensure!(
                    !mode.is_empty()
                        && mode
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                        && seen.insert((n, trial, mode.to_owned())),
                    "invalid or duplicate trial"
                );
                let hash = item["binary"]
                    .as_str()
                    .context("missing build hash")?
                    .to_lowercase();
                ensure!(
                    hash.len() == 64
                        && hash.bytes().all(|b| b.is_ascii_hexdigit())
                        && binary.get_or_insert(hash.clone()) == &hash,
                    "changed probe"
                );
                let path = dir.join(format!("{round}-{mode}")).join(if n == 261632 {
                    "256k".into()
                } else {
                    n.to_string()
                });
                let r = load(&path.join("resident.json"))?;
                let prompt = hex::encode(Sha256::digest(fs::read(path.join("prompt.txt"))?));
                let ids: Vec<u32> = serde_json::from_value(r["generated"].clone())?;
                let t = &r["timing"];
                let p = &r["placement"];
                let m = &r["memory"];
                ensure!(
                    r["prompt_tokens"] == n
                        && item["prompt"]
                            .as_str()
                            .is_some_and(|h| h.eq_ignore_ascii_case(&prompt))
                        && prompts.entry(n).or_insert(prompt.clone()) == &prompt
                        && t["diagnostic"] == false
                        && ids.len() == 512
                        && r["text"]
                            .as_str()
                            .is_some_and(|s| s.trim().starts_with("Marigold")),
                    "incomplete run or changed input"
                );
                let gaps: Vec<f64> = serde_json::from_value(t["inter_token_ms"].clone())?;
                ensure!(
                    gaps.len() == 511 && gaps.iter().all(|v| *v >= 0.),
                    "invalid timing"
                );
                let digest = hex::encode(Sha256::digest(
                    ids.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>(),
                ));
                let state = json!([digest, r["calls"]["cpu"], r["promotion"]["triples"]]);
                ensure!(
                    refs.entry((n, number(p, "gpu_experts")?))
                        .or_insert(state.clone())
                        == &state,
                    "changed prediction or routing"
                );
                let b = &r["basin"];
                if !b.is_null() {
                    ensure!(
                        number(b, "hits")? + number(b, "misses")? + number(b, "prefix")?
                            == if n == 32768 { 0 } else { 511 * 10 * 512 },
                        "unexpected selected pages"
                    )
                }
                let elapsed = positive(t, "loaded_ttft_s")? + gaps.iter().sum::<f64>() / 1000.;
                let mut row = json!({"trial":trial,"mode":mode,"input":n,"ctx":r["ctx"],"output":512,"gpu_experts":p["gpu_experts"],
                    "gpu_expert_bytes":p["gpu_expert_bytes"],"kv_device":p["reserve"]["kv_q8"],"kv_host":p["reserve"]["basin_host"],
                    "gpu_allocated":m["gpu_allocated"],"peak_dxgi":m["peak_dxgi_sampled"],"peak_working_set":m["after"]["peak_working_set"],"min_free":m["min_host_free_sampled"],
                    "cpu_routes":r["calls"]["cpu"],"promoted":r["promotion"]["triples"],"promotion_s":r["promotion"]["seconds"],"expert_h2d":r["stream"]["weight_bytes"],
                    "load_s":t["load_s"],"ttft_s":t["loaded_ttft_s"],"prefill":t["prefill_tps"],"decode":t["decode_tps"],"delivered":512./elapsed,"elapsed_s":elapsed,
                    "p50_ms":t["p50_ms"],"p95_ms":t["p95_ms"],"p99_ms":t["p99_ms"],"max_ms":gaps.into_iter().fold(0.,f64::max),"ple_wait_ns":r["ple"]["wait_ns"],
                    "prompt_sha256":prompt,"ids_sha256":digest,"exe_sha256":hash});
                for (dest, k) in [
                    ("kv_prefill_h2d", "prefill_read"),
                    ("kv_decode_h2d", "decode_read"),
                    ("kv_write", "write"),
                    ("kv_d2d", "d2d"),
                    ("prefill_joins", "joins"),
                    ("join_ns", "join_ns"),
                    ("prefix_hits", "prefix"),
                    ("clock_hits", "hits"),
                    ("misses", "misses"),
                    ("open_tail_rows", "tail"),
                ] {
                    row[dest] = b[k].as_u64().unwrap_or(0).into();
                }
                rows.push(row)
            }
        }
        ensure!(rows.len() > before, "no completed trials");
        offset = next;
    }
    Ok(json!(rows))
}
