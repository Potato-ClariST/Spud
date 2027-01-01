//! Audit matched JSONL comparisons before pooling their timings by variant.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn run(file: &Path) -> Result<Value> {
    let mut groups: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut manifest = BTreeMap::new();
    let mut binary = None;
    let mut counts = None;
    let mut expected = None;
    let mut total = 0;
    for line in BufReader::new(File::open(file)?).lines() {
        let mut row: Value = serde_json::from_str(&line?)?;
        // Older JSONL files predate the expected trial count.
        let declared = row
            .get("expected_trials")
            .map(|_| number(&row, "expected_trials"))
            .transpose()?;
        ensure!(
            *expected.get_or_insert(declared) == declared,
            "trial count changed"
        );
        total += 1;
        let mode = row["mode"].as_str().context("missing variant")?.to_string();
        ensure!(
            !mode.is_empty()
                && mode.len() <= 32
                && mode.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'),
            "invalid mode"
        );
        let run = number(&row, "run")?;
        let case = row["case"].as_str().context("missing case")?.to_owned();
        for k in ["binary", "input_hash", "output_hash"] {
            ensure!(
                row[k]
                    .as_str()
                    .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())),
                "missing hash"
            );
        }
        ensure!(
            binary.get_or_insert(row["binary"].clone()) == &row["binary"],
            "different executable"
        );
        let seen = manifest.entry(mode.clone()).or_insert_with(BTreeSet::new);
        ensure!(seen.insert((run, case)), "duplicate trial");
        let n = number(&row, "generated")?;
        ensure!(n > 0, "empty generation");
        if row["total_s"].is_null() {
            let gaps: Vec<f64> = serde_json::from_value(row["timing"]["inter_token_ms"].clone())?;
            ensure!(
                gaps.len() as u64 == n - 1 && gaps.iter().all(|x| *x >= 0.),
                "missing resident gaps"
            );
            row["total_s"] = (positive(&row, "ttft_s")? + gaps.iter().sum::<f64>() / 1000.).into();
        }
        let decode = positive(&row, "total_s")? - positive(&row, "ttft_s")?;
        ensure!(
            decode >= 0. && (n == 1 || decode > 0.),
            "invalid decode time"
        );
        groups.entry(mode).or_default().push(row);
    }
    ensure!(!groups.is_empty(), "no measurements");
    if let Some(Some(n)) = expected {
        ensure!(
            n == total,
            "incomplete comparison: expected {n} trials, read {total}"
        );
    }
    let mut variants = json!({});
    for (name, rows) in groups {
        ensure!(
            *counts.get_or_insert(&manifest[&name]) == &manifest[&name],
            "incomplete matched trials"
        );
        let n = rows.len();
        let samples = rows.iter().collect::<Vec<_>>();
        let intervals = sum(&samples, "generated").unwrap() - n as f64;
        let decode: f64 = rows
            .iter()
            .filter(|r| r["generated"] != 1)
            .map(|r| r["total_s"].as_f64().unwrap() - r["ttft_s"].as_f64().unwrap())
            .sum();
        let tails = rows
            .iter()
            .filter_map(|r| r["p95_ms"].as_f64())
            .collect::<Vec<_>>();
        variants[&name] = json!({"requests":n,"generated":sum(&samples,"generated"),"server_s":sum(&samples,"total_s"),
            "decode_tps":per(Some(intervals),Some(decode),1.),"median_ttft_s":stat(&samples,"ttft_s",median),
            "median_p95_ms":(!tails.is_empty()).then(||median(tails)),"client_s":sum(&samples,"client_s"),
            "checked":rows.iter().filter(|r|r["passed"].is_boolean()).count(),"passed":rows.iter().filter(|r|r["passed"]==true).count(),
            "mismatches":rows.iter().filter(|r|r["matches_first"]==false).count(),
            "min_dxgi_margin":stat(&samples,"min_dxgi_margin",|v|v.into_iter().fold(f64::INFINITY,f64::min)),
            "min_host_free":stat(&samples,"min_host_free",|v|v.into_iter().fold(f64::INFINITY,f64::min))});
    }
    Ok(json!({"binary":binary,"variants":variants}))
}
