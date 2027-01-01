use super::*;
/// Prompt and reply length behind `request_seconds`. One long coding turn
/// spends most of its time here in prefill at 32K and decode at 1K.
pub(crate) const REF_PROMPT: f64 = 32768.;
pub(crate) const REF_REPLY: f64 = 1024.;
/// Scores this close are a tie, settled by the lower memory use.
pub(crate) const TIE: f64 = 1.015;

/// Stop repeating a candidate that is clearly behind on its first turn.
pub(crate) fn prune_score(score: f64, best: f64) -> bool {
    score > best * 1.05
}

/// Projected seconds for one uncached reference request.
pub(crate) fn request_seconds(prefill_tps: f64, decode_tps: f64) -> f64 {
    REF_PROMPT / prefill_tps + REF_REPLY / decode_tps
}

/// Find the largest healthy expert count within `step`. `probe` returns
/// `None` for a healthy count, or roughly how many experts too many it holds
/// (zero when unknown). It must judge each count against a reference taken
/// beforehand and never against other counts, so a range that spills
/// everywhere has no winner. Returns nothing when even `low` spills.
pub(crate) fn cliff(
    low: u64,
    high: u64,
    step: u64,
    mut probe: impl FnMut(u64) -> Result<Option<u64>>,
) -> Result<Option<u64>> {
    ensure!(low <= high && step > 0, "invalid expert range");
    let (mut n, mut distance, mut spilled) = (high, step, None);
    let mut healthy = loop {
        let Some(excess) = probe(n)? else {
            break n;
        };
        if n == low {
            return Ok(None);
        }
        spilled = Some(n);
        // Displaced bytes point close to the cliff. Double the distance as
        // well, in case that estimate keeps falling short.
        n = n.saturating_sub(excess.max(distance)).max(low);
        distance *= 2;
    };
    while let Some(edge) = spilled.filter(|n| n - healthy > step) {
        let mid = healthy + (edge - healthy) / 2;
        if probe(mid)?.is_none() {
            healthy = mid;
        } else {
            spilled = Some(mid);
        }
    }
    Ok(Some(healthy))
}

pub(super) fn profile_key(v: &Value) -> Result<&str> {
    v["profile_key"]
        .as_str()
        .filter(|s| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
        .context("invalid profile key")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::native) struct ExpertRange {
    pub low: u64,
    pub high: u64,
    pub count: u64,
}

pub(in crate::native) fn bounds(r: &Value) -> Result<ExpertRange> {
    let p = &r["placement"];
    let high = number(p, "gpu_experts")?;
    let weights = &r["weights"];
    let count = number(weights, "expert_count")?;
    ensure!(
        count > 0
            && count <= u32::MAX as u64
            && high <= count
            && number(p, "cpu_experts")? == count - high,
        "invalid expert count"
    );
    let bytes = number(weights, "experts")?;
    // Prices repeat in placement order. Uniform packs need just one price.
    let cycle: Vec<u64> = match weights.get("expert_cycle_bytes") {
        Some(c) => serde_json::from_value(c.clone())?,
        None => vec![bytes / count],
    };
    let period = cycle.len() as u64;
    ensure!(
        period > 0 && count % period == 0 && !cycle.contains(&0),
        "invalid expert price cycle"
    );
    let price = |n: u64| {
        let full = cycle.iter().map(|&v| v as u128).sum::<u128>();
        let tail = &cycle[..(n % period) as usize];
        full * (n / period) as u128 + tail.iter().map(|&v| v as u128).sum::<u128>()
    };
    ensure!(
        price(count) == bytes as u128 && price(high) == number(p, "gpu_expert_bytes")? as u128,
        "inconsistent expert sizes"
    );
    let reserve = &p["reserve"];
    let mutable = number(reserve, "recurrence")?
        + number(reserve, "convolution")?
        + crate::plan::Reserve::PENDING;
    let extra = crate::plan::balance::server_overhead(mutable, true);
    let mut free = number(&r["budget"], "host_available")?
        .checked_sub(number(p, "host_required")? + extra)
        .context("insufficient RAM for serving buffers")?;
    let mut low = high;
    while low > 0 {
        let size = cycle[(low as usize - 1) % cycle.len()];
        if size > free {
            break;
        }
        low -= 1;
        free -= size;
    }
    Ok(ExpertRange { low, high, count })
}

/// Check a tuning report against the request before anything is saved.
pub(super) fn winner<'a>(
    report: &'a Value,
    pins: &Value,
    key: &str,
    mode: &str,
    runs: u32,
) -> Result<&'a Value> {
    let trials = report["results"]
        .as_array()
        .context("missing hardware trials")?;
    let best = number(report, "winner").context("no hardware candidate passed")? as usize;
    let best = trials.get(best).context("invalid winner")?;
    ensure!(
        report["schema"] == 2
            && report["profile_key"] == key
            && report["workload"] == TUNE_WORKLOAD
            && report["speculation"] == mode
            && trials.iter().enumerate().all(|(i, r)| r["id"] == i)
            && best["ok"] == true,
        "incomplete hardware results"
    );
    ensure!(
        best["pruned"] != true
            && best["samples"]
                .as_array()
                .is_some_and(|s| s.len() == runs as usize),
        "the winner is missing measured rounds"
    );
    if report["direct"] == true {
        let mode = report["speculation"]
            .as_str()
            .context("missing direct mode")?;
        let s: crate::plan::profile::DirectSettings =
            serde_json::from_value(best["settings"].clone())?;
        s.validate(mode)?;
        ensure!(
            best["speculation"] == mode
                && best["scan"]["slow_bytes"] == 0
                && pins
                    .as_object()
                    .unwrap()
                    .iter()
                    .all(|(k, v)| best["settings"][k] == *v),
            "direct placement, scan or pins changed"
        );
        for name in ["prefill_tps", "decode_tps", "score_s", "min_gpu_gb_s"] {
            positive(best, name)?;
        }
        return Ok(best);
    }
    // The last probe belongs to the worker that the winner was left on.
    let probe = report["search"]
        .as_array()
        .and_then(|p| p.last())
        .context("missing residency checks")?;
    ensure!(
        probe["rejected"].is_null()
            && probe["slow_bytes"] == 0
            && probe["gpu_experts"] == best["settings"]["gpu_experts"],
        "the winner did not pass its residency check"
    );
    for name in ["prefill_tps", "decode_tps", "score_s", "min_gpu_gb_s"] {
        positive(best, name)?;
    }
    ensure!(
        best["settings"].as_object().is_some_and(|m| m.len() == 15)
            && pins
                .as_object()
                .unwrap()
                .iter()
                .all(|(k, v)| best["settings"][k] == *v),
        "pinned settings changed"
    );
    Ok(best)
}
