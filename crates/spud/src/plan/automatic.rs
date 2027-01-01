//! Shared scheduling policy for a device-routed, streamed MoE worker.
//! No model name, expert count, layer geometry or GPU capacity lives here.
//! The pack adapter supplies matrix layouts and the planner prices each option.
use super::{Kernels, KvValue};
use serde::Serialize;
use serde_json::Value;

/// `chosen` holds the command line. Its precision switches are independent of placement.
pub(crate) fn streamed(kv_v: KvValue, exact_scores: bool, chosen: Kernels) -> Kernels {
    let mut kernels = Kernels {
        q8_prompt: chosen.q8_prompt,
        rdna4: true,
        wmma_scores: !exact_scores,
        kv_v,
        ..Kernels::default()
    };
    kernels.gpu_defaults();
    kernels
}

/// Serving switches that the tuning request cannot judge. It is greedy and
/// decodes 192 tokens, too short for cache reuse. The paired runs in
/// docs/native-tuning.md decide instead, per draft mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Serving {
    pub window_cache: bool,
    pub replay_delta: bool,
    pub gpu_sampling: bool,
    pub decode_promote: bool,
}

/// Modes without paired runs of their own keep every switch off.
pub(crate) fn serving(mode: &str) -> Serving {
    let mtp = mode == "mtp-2";
    Serving {
        window_cache: mtp,
        replay_delta: mtp,
        gpu_sampling: mtp || mode == "off",
        decode_promote: mtp,
    }
}

/// Saved choices that `worker_args` leaves out.
pub(crate) const PROFILE_ONLY: [&str; 5] = [
    "prefill_loan",
    "window_cache",
    "replay_delta",
    "gpu_sampling",
    "decode_promote",
];

// Controllers launch the same executable in manual mode for fixed trials.
// Keep the switches derived from the same kernel policy as plan and serve.
pub(crate) fn worker_args() -> impl Iterator<Item = &'static str> {
    let k = streamed(KvValue::Q8, false, Kernels::default());
    [
        (k.stream_experts, "--stream-experts"),
        (k.wide_experts, "--wide-experts"),
        (k.stage_16, "--stage-16"),
        (k.device_routing, "--device-routing"),
        (k.packed_kv, "--packed-kv"),
        (k.fused_decode, "--fused-decode"),
        (k.gpu_prompt_groups, "--gpu-prompt-groups"),
        (k.early_stage, "--early-stage"),
        (k.prefetch_experts, "--prefetch-experts"),
        (k.device_routing, "--map-embedding"),
    ]
    .into_iter()
    .filter_map(|(on, flag)| on.then_some(flag))
}

// A single lookup may need few pages, but a prompt tile has many independent
// lookups. Keep non-queueing drives serial and measure alternatives separately.
pub(crate) fn storage_depths(info: Option<&Value>) -> Vec<u64> {
    let info = info.unwrap_or(&Value::Null);
    match (info["command_queueing"].as_bool(), info["bus"].as_str()) {
        // The pool hides its drives. NVMe members need depth to fill the wide
        // first tile of a prompt loan, and slower ones only queue the reads.
        (_, Some("Storage Spaces")) => vec![64, 16, 4],
        (Some(false), _) => vec![1],
        (_, Some("NVMe")) => vec![64, 32, 16],
        (_, Some("USB")) => vec![4, 2, 1],
        _ => vec![8, 4, 1],
    }
}

/// Prefer fewer staging passes on long prompts. Only widen when a candidate
/// fits both budgets and retains at least 15/16 of the base resident weights.
/// Compare bytes so mixed quantizations and different expert counts work too.
pub(super) fn prompt_tile(
    base: u64,
    limit: u64,
    mut resident_bytes: impl FnMut(u64) -> Option<u64>,
) -> u64 {
    if base < 2 || limit <= base {
        return base;
    }
    let Some(bytes) = resident_bytes(base).filter(|&v| v > 0) else {
        return base;
    };
    [base * 2, base + base / 2]
        .into_iter()
        .find(|&rows| {
            rows <= limit && resident_bytes(rows).is_some_and(|v| v >= bytes - bytes / 16)
        })
        .unwrap_or(base)
}

#[test]
fn tile_selection_uses_the_live_budget() {
    let quote = |n| match n {
        256 => Some(1600),
        384 => Some(1500),
        512 => Some(1499),
        _ => None,
    };
    assert_eq!(prompt_tile(256, 512, quote), 384);
    assert_eq!(prompt_tile(256, 300, quote), 256);
    assert_eq!(prompt_tile(256, 512, |_| Some(512)), 512);
    assert_eq!(prompt_tile(256, 512, |n| (n == 256).then_some(100)), 256);
    assert_eq!(prompt_tile(256, 512, |_| None), 256);
}
