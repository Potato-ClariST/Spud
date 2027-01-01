use super::*;
use stream::{Answer, Worker};

use super::prompts::*;
const PANEL: [&str; 2] = ["english", "count"];

pub(super) fn validate_context(pack: &crate::Model, ctx: u64) -> Result<()> {
    let assets = &pack.inventory.tokenizer;
    let encoder = crate::chat::Encoder::new(assets)?;
    let numbers = count(100);
    for name in PANEL {
        let mut req: crate::chat::Request = serde_json::from_value(request(name, true))?;
        let prompt = encoder.encode(&mut req)?;
        let answer = match name {
            "english" => EN,
            "count" => &numbers,
            _ => unreachable!(),
        };
        let min = prompt.ids.len() + crate::tokenizer::encode(assets, answer)?.len() + 3;
        ensure!(
            ctx >= min as u64,
            "{name} requires at least {min} context positions, got {ctx}"
        );
    }
    Ok(())
}

fn check(name: &str, a: &Answer) -> bool {
    if a.reasoning.trim().is_empty() || a.finish != "stop" || !a.calls.is_empty() {
        return false;
    }
    let text = a.content.trim();
    match name {
        "warmup" => matches!(text, "OK" | "OK."),
        "english" => text == EN,
        "count" => text == count(100),
        _ => false,
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Trial {
    Startup,
    Browser,
}

pub(super) fn measure(
    cmd: &mut Command,
    settings: &Value,
    plan: &Value,
    mode: &str,
    margin: u64,
    trial: Trial,
) -> Result<Value> {
    let worker = Worker::start(cmd)?;
    let mut samples = vec![];
    let mut minimum = u64::MAX;
    let mut outputs = std::collections::HashMap::new();
    for name in std::iter::once("warmup").chain(PANEL) {
        let (a, r) = worker
            .request(&request(name, true))
            .with_context(|| format!("{name} request failed"))?;
        ensure!(
            check(name, &a)
                && outputs
                    .entry(name)
                    .or_insert_with(|| a.content.trim().to_owned())
                    == a.content.trim(),
            "{name} response failed validation"
        );
        let m = &r["mtp"];
        ensure!(
            r["greedy"] == false
                && r["thinking"] == true
                && r["elastic"] == true
                && r["device_routing"] == true
                && r["stop_rollback"] == false
                && r["tools"] == false
                && r["limit"] == 4096
                && number(&r, "generated")? <= 4096
                && r["speculation"] == mode
                && r["configured_depth"] == mode
                && m["vocab_policy"] == "adaptive"
                && r["gpu_experts"] == settings["gpu_experts"]
                && r["prefill_tile"] == settings["prefill_chunk"]
                && r["threads"] == settings["threads"]
                && settings
                    .get("ple_queue_depth")
                    .is_none_or(|d| d == &r["ple_queue_depth"])
                && r["ctx"] == settings["ctx"]
                && r["kv_v"] == settings["kv_v"]
                && r["kv_k"] == plan["kv_k"]
                && r["cached"] == 0
                && r["gpu_allocated"] == plan["placement"]["gpu_required"]
                && r["host_headroom"] == plan["budget"]["host_headroom"],
            "{name} worker settings mismatch"
        );
        minimum = minimum.min(number(&r, "min_dxgi_margin")? / MIB);
        ensure!(minimum >= margin, "insufficient DXGI margin");
        if name == "warmup" {
            if trial == Trial::Startup {
                return Ok(
                    json!({"tile":settings["prefill_chunk"], "experts":settings["gpu_experts"],
                    "check":"warmup", "min_dxgi_margin_mib":minimum}),
                );
            }
            continue;
        }
        let steps = number(m, "draft_steps")?;
        let generated = number(&r, "generated")?;
        let ttft = positive(&r, "ttft_s")?;
        let total = positive(&r, "total_s")?;
        let rate = positive(&r, "decode_tps")?;
        ensure!(
            steps > 0
                && steps
                    == number(m, "hk_steps")?
                        + number(m, "shortlist_steps")?
                        + number(m, "full_steps")?
                && m["hybrid_steps"] == 0
                && generated >= 2
                && total > ttft
                && ((generated - 1) as f64 / (total - ttft) / rate - 1.).abs() < 1e-8,
            "{name} invalid draft or decode counters"
        );
        samples.push(
            json!({"name":name,"tps":rate,"draft_ms":positive(m,"draft_s")?*1000./steps as f64,
            "p95_ms":positive(&r,"p95_ms")?,"ttft_s":ttft,"total_s":total,"prompt":r["prompt"]}),
        );
    }
    // The same visible answer can use different reasoning lengths.
    // Estimate one long prompt followed by 512 decode intervals.
    let ttft = positive(&samples[0], "ttft_s")?;
    let decode = positive(&samples[1], "tps")?;
    Ok(
        json!({"tile":settings["prefill_chunk"],"experts":settings["gpu_experts"],
            "prefill_tps":positive(&samples[0],"prompt")?/ttft,
            "decode_tps":decode,"score_s":ttft+512.0/decode,
            "min_dxgi_margin_mib":minimum,"samples":samples}),
    )
}
