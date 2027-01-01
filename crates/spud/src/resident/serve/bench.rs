//! Native, local benchmarks. Use the same worker and sampler as Chat
//! Completions without binding a socket, saving history or executing tools.
use super::{Model, Options as Server, Worker, api::Reply, guard, hip, plan};
use crate::plan::tune;
use anyhow::{Context, Result, bail, ensure};
use clap::ArgMatches;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::Instant;

#[cfg(all(test, feature = "matrix-trial"))]
mod placement;
pub(crate) const WORKLOAD: &str = "balanced-high-v1";
pub(crate) const TUNE_WORKLOAD: &str = "prefill-decode-v1";

#[derive(Clone, Copy, clap::ValueEnum, PartialEq)]
enum Suite {
    Acceptance,
    Tune,
}

#[derive(clap::Args)]
#[group(id = "BenchOptions")]
pub(crate) struct Options {
    /// Replay the original short greedy checks (acceptance only).
    #[arg(long)]
    greedy_control: bool,
    #[arg(long, value_enum)]
    suite: Suite,
    /// Smallest DXGI margin a tuning trial may reach.
    #[arg(long, default_value_t = plan::MIN_GPU_MARGIN_MIB)]
    min_gpu_margin_mib: u64,
    #[arg(long,value_parser=clap::value_parser!(u32).range(1..=7))]
    runs: Option<u32>,
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    server: Server,
}

mod cases;
mod direct;
mod search;
mod trials;
mod workload;
use crate::native::probes::{balanced_high, coding, input};

mod progress;
use progress::tune_progress;

fn thinking_turn(data: &Value, m: &Value) -> bool {
    m["greedy"] == false
        && m["thinking"] == true
        && data["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
}

pub(super) fn turn(worker: &mut Worker, body: &Value) -> Result<(Value, Value)> {
    worker.prefix = None;
    let mut request = serde_json::from_value(body.clone())?;
    let start = Instant::now();
    let (prompt, limit, stops) = worker.prepare(&mut request)?;
    let (reads, wait) = {
        let ple = worker
            .rt
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .reader();
        (ple.reads, ple.wait_ns)
    };
    let (data, mut metrics) = Reply::benchmark(&request, |reply| {
        worker.generate(&request, reply, prompt, limit, stops, (start, 0.))
    })?;
    let ple = worker
        .rt
        .ple
        .as_mut()
        .context("missing Qwen4 PLE pipeline")?
        .reader();
    metrics["ple_reads"] = (ple.reads - reads).into();
    metrics["ple_wait_ms"] = ((ple.wait_ns - wait) as f64 / 1e6).into();
    metrics["prefill_tps"] =
        (metrics["prompt"].as_f64().unwrap() / metrics["ttft_s"].as_f64().unwrap()).into();
    Ok((data, metrics))
}

fn answer(data: &Value) -> &str {
    data["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
}

fn check_code(data: &Value, m: &Value, expected: &str, greedy: bool) -> Result<()> {
    let value = answer(data);
    ensure!(
        m["cached"] == 0 && m["prompt"].as_u64().is_some_and(|n| n <= 2048),
        "incomplete, cached or oversized coding turn"
    );
    if greedy {
        ensure!(
            m["generated"] == 128 && value.len() >= 100 && expected.starts_with(value),
            "incorrect greedy Python assignment prefix"
        );
    } else {
        ensure!(
            thinking_turn(data, m)
                && data["choices"][0]["finish_reason"] == "stop"
                && value == expected,
            "missing reasoning or incomplete Python assignment"
        );
    }
    for k in ["decode_tps", "p95_ms", "ttft_s", "total_s"] {
        ensure!(
            m[k].as_f64().is_some_and(|v| v.is_finite() && v > 0.),
            "invalid {k}"
        );
    }
    Ok(())
}

fn acceptance(mut worker: Worker, key: String, runs: u32, greedy: bool) -> Result<Value> {
    let (body, expected) = coding(&worker.model);
    let hk = "海晴中心將於星期六下午三時舉行換書活動。";
    let tool = workload::lookup(&worker.model);
    let mut results = vec![];
    for (name, mut request, want) in [
        ("coding", body, expected.as_str()),
        (
            "python",
            input(
                &worker.model,
                "Complete this Python function. Reply only with the missing return statement, using a + b. No markdown.\ndef add(a, b):\n    ...",
                32,
            ),
            "return a + b",
        ),
        (
            "retrieval",
            input(
                &worker.model,
                "The identifier is CORAL-731. Reply only with the identifier.",
                32,
            ),
            "CORAL-731",
        ),
        (
            "hk",
            input(
                &worker.model,
                &format!(
                    "Copy this text exactly once, without explanation or translation. Output only the following text:\n{hk}"
                ),
                64,
            ),
            hk,
        ),
        ("tool", tool, "abc"),
    ] {
        if !greedy {
            balanced_high(&mut request);
        }
        let mut samples = vec![];
        let mut reference = None;
        let mut ok = true;
        for round in 0..=runs {
            eprintln!("Acceptance {name}, round {round}/{runs} (0 is warm-up)");
            let (data, m) = turn(&mut worker, &request)?;
            let msg = &data["choices"][0]["message"];
            if !greedy {
                ok &= thinking_turn(&data, &m)
                    && data["choices"][0]["finish_reason"]
                        == if name == "tool" { "tool_calls" } else { "stop" };
            }
            let observed = if name == "tool" {
                let call = &msg["tool_calls"][0]["function"];
                let args = serde_json::from_str::<Value>(call["arguments"].as_str().unwrap_or(""))
                    .unwrap_or_default();
                ok &= call["name"] == "lookup"
                    && args["key"] == want
                    && msg["tool_calls"].as_array().is_some_and(|a| a.len() == 1);
                call.to_string()
            } else {
                if name == "coding" {
                    ok &= check_code(&data, &m, want, greedy).is_ok();
                } else {
                    ok &= answer(&data) == want;
                }
                answer(&data).to_owned()
            };
            ok &=
                reference.get_or_insert_with(|| observed.clone()) == &observed && m["cached"] == 0;
            if round != 0 {
                samples.push(m);
            }
        }
        results.push(json!({"name":name,"ok":ok,"samples":samples,
            "prompt_sha256":hex::encode(Sha256::digest(request.to_string())),
            "response":reference}));
    }
    Ok(
        json!({"schema":1,"suite":"acceptance","profile_key":key,"workload":if greedy {"greedy-control"} else {WORKLOAD},
        "ok":results.iter().all(|r|r["ok"]==true),"results":results}),
    )
}

pub(crate) fn run(mut opts: Options, args: &ArgMatches) -> Result<()> {
    match opts.suite {
        Suite::Acceptance => opts.server.check_startup(args)?,
        // The trials bring their own rolling placement.
        Suite::Tune => opts.server.reject_conflicts()?,
    }
    plan::locks::Locks::apply(&mut opts.server.limits, args)?;
    ensure!(
        opts.server.auto_gpu_experts.is_none() && !opts.server.auto_prefill,
        "automatic placement adjustments are for serve only"
    );
    ensure!(
        !opts.server.expert_history && !opts.server.clear_expert_history,
        "benchmarks do not use expert history"
    );
    ensure!(
        !opts.server.dynamic_experts,
        "test dynamic experts with a live serve worker"
    );
    let tuning = opts.suite == Suite::Tune;
    ensure!(
        !tuning || !opts.greedy_control,
        "--greedy-control is for acceptance only"
    );
    if tuning {
        // SAFETY: bench is still single threaded and has not loaded HIP.
        // Freed trial memory must return to the driver before the next load.
        unsafe { std::env::set_var("GPU_RESOURCE_CACHE_SIZE", "0") };
    } else if !opts.greedy_control {
        eprintln!("Balanced sampling, High thinking, seed 42, up to 4096 output tokens");
    }
    ensure!(
        !tuning || opts.runs.is_none_or(|n| matches!(n, 3 | 5 | 7)),
        "tuning needs 3, 5 or 7 measured rounds"
    );
    let server = &mut opts.server;
    let margin = opts
        .min_gpu_margin_mib
        .checked_mul(1 << 20)
        .context("GPU margin overflow")?;
    if tuning {
        tune_progress(json!({"stage":"prepare"}));
    }
    let mut pack = server.limits.open_model(false)?;
    if !pack.spec.is_qwen4() {
        ensure!(tuning, "acceptance suite requires Qwen4");
        let report = direct::run(&mut opts, args, pack, margin)?;
        if opts.json {
            println!("{report}");
        } else {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        return Ok(());
    }
    if !server.trust_verified {
        // Buffered hashing of the sidecar would leave its pages in the file
        // cache. Windows then serializes the direct reads that serve uses,
        // so the benchmark would measure a much slower disk.
        crate::resident::ple::verify_for_serving(&mut pack)?;
    }
    #[cfg(feature = "dflash-eval")]
    server.inspect_draft()?;
    if tuning {
        server.profile.no_profile = true;
    }
    server
        .profile
        .resolve(&pack, &mut server.limits, &mut server.depth, args)?;
    let key = server
        .limits
        .profile
        .key
        .clone()
        .context("missing hardware profile key")?;
    let report = if tuning {
        let panel = tune::panel(
            &pack,
            &mut server.limits,
            &mut server.depth,
            args,
            opts.json,
        )?;
        let request = trials::Request {
            key,
            panel,
            runs: opts.runs.unwrap_or(3),
            margin,
        };
        trials::run(opts.server, pack, request)?
    } else {
        // The same defaults as serve, including --no-profile and explicit kernels.
        tune::default_on_miss(&pack, &mut server.limits, &mut server.depth, args)?;
        let worker = Worker::load_configured(opts.server, pack, false)?;
        acceptance(worker, key, opts.runs.unwrap_or(3), opts.greedy_control)?
    };
    if opts.json {
        println!("{report}");
    } else {
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    if !tuning && report["ok"] != true {
        bail!("acceptance checks failed");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
