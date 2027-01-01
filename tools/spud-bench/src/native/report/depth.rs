//! Evaluate a single speculative-depth switch on matched fixed-depth traces.
use super::*;
use std::collections::HashMap;
#[derive(Clone)]
struct Turn {
    total: f64,
    first: f64,
    gaps: Vec<f64>,
    rounds: u64,
    probe: Option<(usize, f64, f64)>,
}
fn checked(r: &Value, d: usize) -> Result<Turn> {
    let gaps: Vec<f64> = serde_json::from_value(r["t3"]["gaps_ms"].clone())
        .context("build the depth suite with --features t3-trace")?;
    let n = gaps.len();
    let total = positive(r, "total_s")?;
    let first = positive(r, "ttft_s")?;
    ensure!(
        r["generated"] == n + 1
            && first <= total
            && (n == 0 || first < total)
            && gaps.iter().all(|v| *v >= 0.)
            && gaps.iter().sum::<f64>() <= (total - first) * 1000. + 0.001,
        "invalid timing trace"
    );
    let mut turn = Turn {
        total,
        first,
        gaps,
        rounds: 0,
        probe: None,
    };
    if d == 0 {
        ensure!(r["mtp"].is_null(), "plain trial has MTP");
        return Ok(turn);
    }
    let m = &r["mtp"];
    let probe = &r["t3"]["probe"];
    ensure!(n <= 128 + d || !probe.is_null(), "missing probe");
    for sample in [m, &probe["mtp"]] {
        let early = !std::ptr::eq(sample, m);
        if early && probe.is_null() {
            continue;
        }
        let k = if early {
            number(probe, "intervals")? as usize
        } else {
            n
        };
        let [zero, one, two]: [u64; 3] = serde_json::from_value(sample["accepted"].clone())?;
        ensure!(
            zero <= n as u64 && one <= n as u64 && two <= n as u64,
            "invalid histogram"
        );
        let rounds = zero + one + two;
        let first = number(sample, "first_proposed")?;
        let second = number(sample, "proposed")?
            .checked_sub(first)
            .context("invalid proposals")?;
        let tested = number(sample, "second_tested")?;
        let emitted = k as u64;
        ensure!(
            two <= tested
                && tested <= second
                && second <= first
                && first <= rounds
                && tested <= one + two
                && one + two <= first
                && (emitted..=(d as u64 + 1) * rounds).contains(&number(sample, "verified_rows")?)
                && (emitted..=emitted + u64::from(!early && r["finish"] == "stop"))
                    .contains(&(rounds + one + 2 * two))
                && (d == 2 || second == 0),
            "inconsistent depth counters"
        );
        if early {
            ensure!(
                (128..=128 + d).contains(&k)
                    && k < n
                    && number(probe, "mapped")? <= number(r, "mapped_triples")?,
                "invalid probe"
            );
            for key in [
                "proposed",
                "first_proposed",
                "second_tested",
                "verified_rows",
            ] {
                ensure!(
                    number(sample, key)? <= number(m, key)?,
                    "probe exceeds final counts"
                )
            }
            let final_bins: [u64; 3] = serde_json::from_value(m["accepted"].clone())?;
            ensure!(
                [zero, one, two]
                    .into_iter()
                    .zip(final_bins)
                    .all(|(a, b)| a <= b),
                "invalid early counts"
            );
            if tested > 0 {
                turn.probe = Some((
                    k,
                    (one + two) as f64 / first as f64,
                    two as f64 / tested as f64,
                ));
            }
        } else {
            turn.rounds = rounds
        }
    }
    Ok(turn)
}
struct Group {
    turns: [Turn; 3],
    run: u64,
    high: bool,
    train: bool,
    hash: String,
}
fn groups(path: &Path) -> Result<Vec<Group>> {
    let mut rows: Vec<[Value; 3]> = vec![];
    let mut indices = HashMap::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let r: Value = serde_json::from_str(&line?)?;
        if r["split"] == "warm" {
            continue;
        }
        let d = number(&r, "depth")? as usize;
        ensure!(
            d <= 2
                && r["greedy"] == true
                && r["cached"] == 0
                && r["speculation"] == ["off", "mtp-1", "mtp-2"][d]
                && r["configured_depth"] == r["speculation"]
                && r["thinking"] == (r["effort"] == "high")
                && (r["split"] == "train" || r["split"] == "test")
                && (r["effort"] == "high" || r["effort"] == "off"),
            "invalid depth trial"
        );
        let key = (
            number(&r, "run")?,
            r["case"].as_str().context("missing case")?.to_owned(),
        );
        let index = *indices.entry(key).or_insert_with(|| {
            rows.push(Default::default());
            rows.len() - 1
        });
        ensure!(rows[index][d].is_null(), "duplicate depth trial");
        rows[index][d] = r;
    }
    rows.into_iter()
        .map(|g| {
            for k in [
                "input_hash",
                "output_hash",
                "prompt",
                "generated",
                "effort",
                "split",
                "ctx",
                "gpu_experts",
                "prefill_tile",
                "kv_k",
                "kv_v",
                "finish",
            ] {
                ensure!(
                    !g[0][k].is_null() && g[0][k] == g[1][k] && g[0][k] == g[2][k],
                    "missing or mismatched {k}"
                );
            }
            Ok(Group {
                turns: [checked(&g[0], 0)?, checked(&g[1], 1)?, checked(&g[2], 2)?],
                run: number(&g[0], "run")?,
                high: g[0]["effort"] == "high",
                train: g[0]["split"] == "train",
                hash: g[0]["input_hash"]
                    .as_str()
                    .context("invalid hash")?
                    .to_owned(),
            })
        })
        .collect()
}
#[derive(Default)]
struct Fit {
    choice: usize,
    ms: [f64; 2],
}
fn score(test: &[&Group], fit: &[Fit; 2], policy: usize, cost: f64, extra: f64) -> Value {
    let mut previous = HashMap::new();
    let (mut elapsed, mut first, mut decode, mut intervals, mut switches) = (0., 0., 0., 0, 0);
    let mut tails = vec![];
    for g in test {
        let f = &fit[g.high as usize];
        let start = match policy {
            3 => f.choice,
            4 => 2,
            d => d,
        };
        let mut end = start;
        let mut t = g.turns[start].clone();
        if policy == 4
            && let Some((k, p1, p2)) = t.probe
            && (1. + p1) / f.ms[0] > (1. + p1 + p1 * p2) / f.ms[1]
        {
            let suffix = &g.turns[1];
            let final_s = suffix.total - suffix.first - suffix.gaps.iter().sum::<f64>() / 1000.;
            t.gaps[k..].copy_from_slice(&suffix.gaps[k..]);
            t.gaps[k] += cost + extra * f.ms[0];
            t.total = t.first + t.gaps.iter().sum::<f64>() / 1000. + final_s;
            switches += 1;
            end = 1;
        }
        if previous.insert(g.run, end).is_some_and(|d| d != start) {
            switches += 1;
            t.total += cost / 1000.;
            t.first += cost / 1000.;
        }
        elapsed += t.total;
        first += t.first;
        if !t.gaps.is_empty() {
            decode += t.total - t.first;
            intervals += t.gaps.len();
            t.gaps.sort_by(f64::total_cmp);
            tails.push(t.gaps[(t.gaps.len() * 95).div_ceil(100) - 1]);
        }
    }
    json!({"server_s":elapsed,"ttft_s":first,"decode_s":decode,"decode_tps":per(Some(intervals as f64),Some(decode),1.),
        "median_p95_ms":(!tails.is_empty()).then(||median(tails)),"switches":switches})
}
pub(super) fn run(path: &Path, calibration: Option<PathBuf>) -> Result<Value> {
    let all = groups(path)?;
    let other = calibration.as_deref().map(groups).transpose()?;
    let train = other
        .as_ref()
        .unwrap_or(&all)
        .iter()
        .filter(|g| g.train)
        .collect::<Vec<_>>();
    let test = all.iter().filter(|g| !g.train).collect::<Vec<_>>();
    ensure!(
        !test.is_empty() && train.iter().all(|a| test.iter().all(|b| a.hash != b.hash)),
        "missing or overlapping holdout"
    );
    let mut fit = [Fit::default(), Fit::default()];
    let mut out = json!({"requests":test.len()});
    for (i, f) in fit.iter_mut().enumerate() {
        let mut total = [0.; 2];
        for (j, seconds) in total.iter_mut().enumerate() {
            let mut rounds = 0;
            for g in train.iter().filter(|g| g.high == (i == 1)) {
                let t = &g.turns[j + 1];
                rounds += t.rounds;
                f.ms[j] += 1000. * (t.total - t.first);
                *seconds += t.total;
            }
            ensure!(rounds > 0 && f.ms[j] > 0., "missing calibration rounds");
            f.ms[j] /= rounds as f64;
        }
        f.choice = if total[0] <= total[1] { 1 } else { 2 };
        out["calibration"][["off", "high"][i]] = json!({"depth":f.choice,"ms":f.ms});
    }
    let mut best = f64::INFINITY;
    for (i, name) in ["plain", "mtp1", "mtp2", "effort", "probe"]
        .into_iter()
        .enumerate()
    {
        let result = score(&test, &fit, i, 5., 1.);
        if i < 3 {
            best = best.min(positive(&result, "server_s")?)
        } else {
            for cost in [0, 5, 25, 100] {
                out["sensitivity_s"][name][cost.to_string()] =
                    score(&test, &fit, i, cost as f64, 1.)["server_s"].clone();
            }
        }
        out["measured_and_estimated"][name] = result;
    }
    for result in out["measured_and_estimated"]
        .as_object_mut()
        .unwrap()
        .values_mut()
    {
        result["saved_pct"] = (100. * (1. - positive(result, "server_s")? / best)).into();
    }
    for extra in [0., 0.5, 1.] {
        out["splice_s"][extra.to_string()] = score(&test, &fit, 4, 5., extra)["server_s"].clone();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn probe_and_reset_costs() {
        let t = Turn {
            total: 1.,
            first: 0.1,
            gaps: vec![1.; 150],
            rounds: 80,
            probe: Some((128, 1., 0.)),
        };
        let g = Group {
            turns: [t.clone(), t.clone(), t],
            run: 0,
            train: false,
            high: false,
            hash: String::new(),
        };
        let f = [
            Fit {
                choice: 1,
                ms: [5., 10.],
            },
            Fit::default(),
        ];
        let r = score(&[&g, &g], &f, 4, 5., 1.);
        assert_eq!(r["switches"], 3);
        assert!((r["server_s"].as_f64().unwrap() - 2.025).abs() < 1e-8);
    }
}
