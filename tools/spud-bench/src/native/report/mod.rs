//! Summaries expose only known labels, numeric counters and timing samples.
use super::*;
use std::io::{BufRead, BufReader};
mod basin;
mod comparison;
mod depth;
mod replay;
mod routes;

#[derive(clap::Args)]
pub struct Options {
    #[command(subcommand)]
    command: Kind,
}
#[derive(clap::Subcommand)]
enum Kind {
    /// Audit a matched resident or streaming comparison and pool results by variant.
    Compare { metrics: PathBuf },
    /// Evaluate a depth trace with independent calibration and holdout requests.
    Depth {
        metrics: PathBuf,
        #[arg(long)]
        calibration: Option<PathBuf>,
    },
    /// Pool server Metrics lines or native comparison JSONL.
    Serve {
        log: PathBuf,
        #[arg(long,value_parser=clap::value_parser!(u64).range(1..))]
        limit: Option<u64>,
    },
    /// Summarize operator samples and optionally validate a group route trace.
    Profile {
        report: PathBuf,
        #[arg(long)]
        trace: Option<PathBuf>,
    },
    /// Forecast KV allocations on captured plain decode routes.
    Replay {
        #[arg(required = true)]
        traces: Vec<PathBuf>,
    },
    /// Check matched BasinKV trials from one or more output directories.
    Basin {
        #[arg(required = true)]
        directories: Vec<PathBuf>,
    },
}
fn load(path: &Path) -> Result<Value> {
    let text = fs::read_to_string(path)?;
    Ok(serde_json::from_str(text.trim_start_matches('\u{feff}'))?)
}
pub fn run(o: Options) -> Result<()> {
    let report = match o.command {
        Kind::Compare { metrics } => comparison::run(&metrics)?,
        Kind::Depth {
            metrics,
            calibration,
        } => depth::run(&metrics, calibration)?,
        Kind::Serve { log, limit } => summarize(BufReader::new(File::open(log)?), limit)?,
        Kind::Profile { report, trace } => routes::profile(&load(&report)?, trace)?,
        Kind::Replay { traces } => {
            let mut rows = vec![];
            for p in traces {
                rows.extend(replay::run(&load(&p)?)?)
            }
            json!(rows)
        }
        Kind::Basin { directories } => basin::run(&directories)?,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

const EVENTS: [(&str, &str); 5] = [
    ("Queue full, HTTP 429,", "http_429"),
    ("Request cancelled", "cancelled"),
    ("Inference failed: host headroom exhausted", "host_headroom"),
    ("Inference failed: live DXGI budget exceeded", "dxgi_budget"),
    ("Inference failed:", "other_failure"),
];
const VOCAB: [&str; 9] = [
    "shortlist_steps",
    "hk_steps",
    "hybrid_steps",
    "full_steps",
    "vocab_switches",
    "observed_tokens",
    "outside_shortlist",
    "outside_hk",
    "outside_hybrid",
];
const DRAFT: [&str; 4] = ["draft_s", "verify_s", "catchup_s", "prefill_s"];

mod counters;
use counters::*;
fn parse(line: &str) -> Result<(Value, Value)> {
    let raw: Value = serde_json::from_str(line)?;
    let mut group = json!({});
    for k in ["speculation", "configured_depth", "kv_k", "kv_v"] {
        let allowed: &[&str] = match k {
            "kv_k" => &["q8", "nvfp4"],
            "kv_v" => &["q8", "q4", "nvfp4"],
            _ => &[
                "off",
                "mtp-1",
                "mtp-2",
                "dflash2",
                "ngram",
                "mtp-2+ngram",
                "mtp-5",
                "ngram-5",
                "mtp-5+ngram-5",
                "mtp-2+ngram-5",
            ],
        };
        ensure!(
            raw[k].is_null() || raw[k].as_str().is_some_and(|v| allowed.contains(&v)),
            "unknown label"
        );
        group[k] = raw[k].clone();
    }
    for k in [
        "greedy",
        "thinking",
        "stream",
        "tools",
        "elastic",
        "device_routing",
    ] {
        ensure!(raw[k].is_null() || raw[k].is_boolean(), "invalid flag");
        group[k] = raw[k].clone();
    }
    for k in ["ctx", "gpu_experts", "prefill_tile", "host_headroom"] {
        ensure!(raw[k].is_null() || raw[k].is_u64(), "invalid setting");
        group[k] = raw[k].clone();
    }
    let m = &raw["mtp"];
    ensure!(m.is_null() || m.is_object(), "invalid MTP");
    let mut policy = m["vocab_policy"].clone();
    if policy.is_null()
        && let Some(short) = m["shortlist"].as_bool()
    {
        policy = if short { "shortlist" } else { "full" }.into();
    }
    ensure!(
        match policy.as_str() {
            Some("full") => m["shortlist"] == false,
            Some("shortlist") => m["shortlist"] == true,
            Some("adaptive" | "adaptive-two" | "hk" | "hybrid") => m["shortlist"].is_null(),
            _ => policy.is_null() && m["shortlist"].is_null(),
        },
        "invalid policy"
    );
    group["shortlist"] = m["shortlist"].clone();
    group["vocab_policy"] = policy;
    group["verify_width"] = Value::Null;
    let mut r = json!({"mtp":m,"dflash2":raw["dflash2"],"ngram":raw["ngram"]});
    for k in [
        "generated",
        "prompt",
        "cached",
        "limit",
        "mapped_bytes",
        "mapped_triples",
        "peak_dxgi",
        "peak_commit",
        "peak_working_set",
        "min_host_free",
        "min_dxgi_margin",
    ] {
        ensure!(raw[k].is_null() || raw[k].is_u64(), "invalid counter");
        r[k] = raw[k].clone();
    }
    let n = number(&r, "generated")?;
    ensure!(
        n > 0 && r["cached"].as_u64().unwrap_or(0) <= r["prompt"].as_u64().unwrap_or(u64::MAX),
        "invalid usage"
    );
    counters(&mut r, &mut group)?;
    for k in ["ttft_s", "total_s", "queue_s", "sse_send_s", "p95_ms"] {
        r[k] = raw[k].clone()
    }
    for k in [
        "ttft_s",
        "total_s",
        "queue_s",
        "sse_send_s",
        "p95_ms",
        "draft_s",
        "verify_s",
        "catchup_s",
        "prefill_s",
    ] {
        ensure!(
            r[k].is_null() || r[k].as_f64().is_some_and(|v| v >= 0.),
            "invalid time"
        );
    }
    let total = positive(&r, "total_s")?;
    let first = r["ttft_s"].as_f64().context("missing TTFT")?;
    ensure!(first < total || first == total && n == 1, "invalid total");
    Ok((group, r))
}

fn stat(rows: &[&Value], key: &str, f: impl FnOnce(Vec<f64>) -> f64) -> Option<f64> {
    if rows.is_empty() {
        return None;
    }
    Some(f(rows
        .iter()
        .map(|v| v[key].as_f64())
        .collect::<Option<_>>()?))
}
fn sum(rows: &[&Value], k: &str) -> Option<f64> {
    stat(rows, k, |v| v.iter().sum())
}
fn per(a: Option<f64>, b: Option<f64>, scale: f64) -> Option<f64> {
    Some(a? * scale / b.filter(|x| *x > 0.)?)
}
fn aggregate(mut g: Value, rows: &[Value]) -> Value {
    let select = |f: fn(&Value) -> bool| rows.iter().filter(|v| f(v)).collect::<Vec<_>>();
    let cold = select(|v| v["cached"] == 0);
    let cached = select(|v| v["cached"].as_u64().is_some_and(|n| n > 0));
    let decode = select(|v| v["generated"] != 1);
    let all = select(|_| true);
    let n = all.len();
    let generated = sum(&all, "generated");
    let delivered = generated.map(|x| x - n as f64);
    let server = sum(&all, "total_s");
    let decode_s = Some(
        decode
            .iter()
            .map(|v| v["total_s"].as_f64().unwrap() - v["ttft_s"].as_f64().unwrap())
            .sum::<f64>(),
    );
    let total = |k: &str| sum(&all, k);
    for k in VOCAB.into_iter().chain([
        "generated",
        "queue_s",
        "sse_send_s",
        "prompt",
        "cached",
        "mapped_bytes",
        "proposed",
        "accepted",
        "second_tested",
        "rounds",
        "verify_passes",
        "verified_rows",
        "plain_steps",
        "ngram_matches",
        "ngram_proposed",
        "ngram_tested",
        "ngram_accepted",
        "draft_s",
        "catchup_s",
        "verify_s",
    ]) {
        g[k] = json!(total(k))
    }
    for k in [
        "peak_dxgi",
        "peak_commit",
        "peak_working_set",
        "prompt",
        "queue_s",
        "min_host_free",
        "min_dxgi_margin",
    ] {
        let dest = match k {
            "prompt" => "max_prompt",
            "queue_s" => "max_queue_s",
            _ => k,
        };
        g[dest] = json!(stat(&all, k, |v| if k.starts_with("min") {
            v.into_iter().fold(f64::INFINITY, f64::min)
        } else {
            v.into_iter().fold(0., f64::max)
        }));
    }
    g["accepted_prefix"] = Value::Null;
    if let Some(bins) = all[0]["accepted_prefix"].as_array()
        && all.iter().all(|v| {
            v["accepted_prefix"]
                .as_array()
                .is_some_and(|b| b.len() == bins.len())
        })
    {
        g["accepted_prefix"] = json!(
            (0..bins.len())
                .map(|i| all
                    .iter()
                    .map(|r| r["accepted_prefix"][i].as_f64().unwrap())
                    .sum::<f64>())
                .collect::<Vec<_>>()
        );
    }
    let extra = json!({"requests":n,"server_s":server,"server_tps":per(generated,server,1.),"decode_s":decode_s,"decode_tps":per(delivered,decode_s,1.),
        "median_ttft_s":stat(&all,"ttft_s",median),"median_cached_ttft_s":stat(&cached,"ttft_s",median),"median_cold_ttft_s":stat(&cold,"ttft_s",median),
        "cold_prefill_tps":per(sum(&cold,"prompt"),sum(&cold,"ttft_s"),1.),"median_request_p95_ms":stat(&decode,"p95_ms",median),
        "cached_requests":total("cached").map(|_|cached.len()),"delivered_per_pass":per(delivered,total("verify_passes"),1.),
        "mapped_triples_per_verified_row":per(total("mapped_triples"),total("verified_rows"),1.),
        "draft_ms_per_delivered":per(total("draft_s"),delivered,1000.),"verify_ms_per_delivered":per(total("verify_s"),delivered,1000.),
        "acceptance":per(total("accepted"),total("proposed"),1.),"first_acceptance":per(total("first_hits"),total("first"),1.),
        "second_acceptance":per(total("second_hits"),total("second"),1.),"second_given_first":per(total("second_hits"),total("second_tested"),1.),
        "draft_prefill_s":total("prefill_s"),"verify_ms_per_round":per(total("verify_s"),total("rounds"),1000.),"verify_ms_per_pass":per(total("verify_s"),total("verify_passes"),1000.)});
    g.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    g
}

fn summarize(reader: impl BufRead, limit: Option<u64>) -> Result<Value> {
    let mut groups: Vec<(Value, Vec<Value>)> = vec![];
    let mut events = json!({});
    for (_, k) in EVENTS {
        events[k] = 0.into()
    }
    let (mut invalid, mut filtered) = (0, 0);
    for line in reader.lines() {
        let line = line?;
        let s = line.trim_start_matches('\u{feff}');
        let body = if let Some(line) = s.strip_prefix("Metrics ") {
            line
        } else if s.starts_with('{') {
            s
        } else {
            if let Some((_, k)) = EVENTS.iter().find(|(prefix, _)| s.starts_with(prefix)) {
                events[*k] = (events[*k].as_u64().unwrap() + 1).into()
            }
            continue;
        };
        let Ok((key, row)) = parse(body) else {
            invalid += 1;
            continue;
        };
        if limit.is_some_and(|v| row["limit"] != v) {
            filtered += 1;
            continue;
        }
        if let Some((_, rows)) = groups.iter_mut().find(|(k, _)| k == &key) {
            rows.push(row)
        } else {
            groups.push((key, vec![row]))
        }
    }
    Ok(
        json!({"limit":limit,"filtered":filtered,"invalid_metrics":invalid,"events":events,
        "groups":groups.into_iter().map(|(k,rows)|aggregate(k,&rows)).collect::<Vec<_>>()}),
    )
}

#[cfg(test)]
mod tests;
