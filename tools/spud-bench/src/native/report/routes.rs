use super::*;
use std::collections::BTreeMap;
pub(super) fn profile(r: &Value, trace: Option<PathBuf>) -> Result<Value> {
    let p = &r["profile"];
    ensure!(
        p.is_object() && r["timing"]["diagnostic"] == true,
        "expected a diagnostic resident report"
    );
    let mut out = json!({"sync_kernels":p["sync_kernels"],"sync_groups":p["sync_groups"]});
    for phase in ["prefill", "decode"] {
        let n = number(&p[phase], "tokens")?;
        if n == 0 {
            continue;
        }
        let mut totals: BTreeMap<String, [f64; 6]> = BTreeMap::new();
        for layer in p[phase]["operators"]
            .as_object()
            .context("missing operators")?
            .values()
        {
            for (name, sample) in layer.as_object().context("invalid layer")? {
                let row = totals.entry(name.clone()).or_default();
                for (i, k) in [
                    "calls",
                    "launches",
                    "bytes",
                    "host_us",
                    "submit_us",
                    "sync_us",
                ]
                .iter()
                .enumerate()
                {
                    row[i] += sample[*k].as_f64().unwrap_or(0.);
                }
            }
        }
        for (name, [calls, launches, bytes, host, submit, sync]) in totals {
            let scale = if name.starts_with("group.") {
                1.
            } else {
                n as f64
            };
            out[phase][name] = json!({"tokens":n,"per_token":scale!=1.,"calls":calls/scale,"launches":launches/scale,"bytes":bytes/scale,
                "host_ms":host/scale/1000.,"submit_ms":submit/scale/1000.,"sync_ms":sync/scale/1000.});
        }
    }
    if let Some(path) = trace {
        out["routes"] = routes(r, BufReader::new(File::open(path)?))?;
    }
    Ok(out)
}
fn routes(r: &Value, reader: impl BufRead) -> Result<Value> {
    let p = &r["placement"];
    let stream = &r["stream"];
    // Reports predating GPU short tiles omit this flag and used CPU overflow
    // for short reference tiles. Mixed layers have always been streamed.
    let cpu_short_tiles = p["kernels"]["cpu_short_tiles"] != false;
    let capacity = if p["kernels"]["stage_16"] == true {
        16
    } else {
        8
    };
    let tile = number(&p["reserve"], "prefill_tile")?;
    let experts = number(p, "gpu_experts")?;
    let prompt = number(r, "prompt_tokens")?;
    ensure!(
        (128..=8192).contains(&tile)
            && prompt <= 1048576
            && experts <= 10240
            && r["profile"]["sync_groups"] == true,
        "expected --profile-groups"
    );
    let cycle: Vec<u64> = if stream.get("expert_cycle_bytes").is_some() {
        serde_json::from_value(stream["expert_cycle_bytes"].clone())?
    } else {
        vec![1664 * 1024; 40]
    };
    ensure!(
        cycle.len() == 40 && cycle.iter().all(|&v| v > 0 && v <= u32::MAX as u64),
        "invalid layer sizes"
    );
    let mut stats = [[0u64; 5]; 2];
    let (mut staged, mut transfers) = (0, 0);
    let mut lines = reader.lines();
    for pos in (0..prompt).step_by(tile as usize) {
        let n = tile.min(prompt - pos);
        for (layer, &size) in cycle.iter().enumerate() {
            let mixed = size != super::super::staging::TRIPLE as u64;
            if !super::super::staging::stage_tile(n, cpu_short_tiles, mixed) {
                continue;
            }
            let row: Value =
                serde_json::from_str(&lines.next().context("incomplete route trace")??)?;
            let first = (experts + 39 - layer as u64) / 40;
            let ids: Vec<u8> = serde_json::from_value(row["ids"].clone())?;
            ensure!(
                row["position"] == pos
                    && row["layer"] == layer
                    && row["resident"] == first
                    && ids.len() == n as usize * 8,
                "trace mismatch at {pos} layer {layer}"
            );
            let mut counts = [0u64; 256];
            for group in ids.as_chunks::<8>().0 {
                for (i, &id) in group.iter().enumerate() {
                    ensure!(!group[..i].contains(&id), "duplicate expert");
                    counts[id as usize] += 1;
                }
            }
            let mut missing = 0u64;
            for (id, len) in counts.into_iter().enumerate().filter(|(_, n)| *n > 0) {
                let remote = id >= first as usize;
                let s = &mut stats[remote as usize];
                missing += remote as u64;
                s[0] += 1;
                s[1] += len;
                for (i, w) in [16, 32, 64].iter().enumerate() {
                    s[2 + i] += len.next_multiple_of(*w) - len;
                }
            }
            staged += missing * size;
            transfers += missing.div_ceil(capacity);
        }
    }
    ensure!(
        lines.next().is_none()
            && stream["triples"] == stats[1][0]
            && stream["pairs"] == stats[1][1]
            && stream["weight_bytes"] == staged
            && stream.get("transfers").is_none_or(|v| *v == transfers),
        "trace and streamed weights disagree"
    );
    let summary = |s: [u64; 5]| json!({"runs":s[0],"pairs":s[1],"16":s[2],"32":s[3],"64":s[4]});
    let mut out = json!({"resident":summary(stats[0]),"staged":summary(stats[1])});
    out["staged"]["transfers"] = transfers.into();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_tail_matches_gpu_cpu_and_legacy_reports() {
        let rows = |pos, n: usize| {
            (0..40).map(move |layer| {
                json!({"position":pos,"layer":layer,"resident":0,
                    "ids":(0..8).cycle().take(n * 8).collect::<Vec<_>>()})
                .to_string()
            })
        };
        let full = rows(0, 128).collect::<Vec<_>>().join("\n");
        let both = rows(0, 128)
            .chain(rows(128, 2))
            .collect::<Vec<_>>()
            .join("\n");
        let mut r = json!({"prompt_tokens":130,"profile":{"sync_groups":true},
            "placement":{"reserve":{"prefill_tile":128},"gpu_experts":0},
            "stream":{"triples":320,"pairs":320*128,"weight_bytes":320*1664*1024,"transfers":40}});
        assert!(routes(&r, full.as_bytes()).is_ok());
        r["placement"]["kernels"]["cpu_short_tiles"] = true.into();
        assert!(routes(&r, full.as_bytes()).is_ok());
        assert!(routes(&r, both.as_bytes()).is_err());
        r["placement"]["kernels"]["cpu_short_tiles"] = false.into();
        r["stream"] = json!({"triples":640,"pairs":320*130,
            "weight_bytes":640*1664*1024,"transfers":80});
        assert!(routes(&r, full.as_bytes()).is_err());
        assert_eq!(
            routes(&r, both.as_bytes()).unwrap()["staged"]["pairs"],
            320 * 130
        );
    }

    #[test]
    fn reject_incomplete_and_duplicate_routes() {
        let r = json!({"prompt_tokens":130,"profile":{"sync_groups":true},"placement":{"reserve":{"prefill_tile":129},"gpu_experts":41},"stream":{"triples":279,"pairs":279*129,"weight_bytes":279*1664*1024}});
        let rows=(0..40).map(|i|json!({"position":0,"layer":i,"resident":if i==0{2}else{1},"ids":(0..8).cycle().take(129*8).collect::<Vec<_>>()} ).to_string()).collect::<Vec<_>>().join("\n");
        assert_eq!(
            routes(&r, rows.as_bytes()).unwrap()["staged"]["16"],
            279 * 15
        );
        assert!(routes(&r, rows.replacen("0,1", "0,0", 1).as_bytes()).is_err());
        assert!(routes(&r, rows.lines().next().unwrap().as_bytes()).is_err());
    }
}
