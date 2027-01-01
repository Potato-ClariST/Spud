//! Non-overlapping accounting of HIP submissions in resident diagnostics.
//! Keep fused kernels intact. A fence includes runtime and queue waiting.
use serde::Serialize;
use std::{collections::BTreeMap, time::Duration};

#[derive(Default, Serialize)]
struct Time {
    launches: u64,
    submit_us: f64,
    sync_us: f64,
    // Includes the stream fence only when sync_kernels is enabled.
    total_us: f64,
    mean_us: f64,
}

impl Time {
    fn add(&mut self, launches: u64, submit: Duration, wait: Duration) {
        self.launches += launches;
        self.submit_us += submit.as_secs_f64() * 1e6;
        self.sync_us += wait.as_secs_f64() * 1e6;
        self.total_us = self.submit_us + self.sync_us;
        self.mean_us = self.total_us / self.launches.max(1) as f64;
    }
}

#[derive(Default, Serialize)]
struct Group {
    #[serde(flatten)]
    total: Time,
    kernels: BTreeMap<&'static str, Time>,
}

#[derive(Default, Serialize)]
#[serde(transparent)]
pub(in crate::resident) struct Costs(BTreeMap<&'static str, Group>);

impl Costs {
    pub(in crate::resident) fn record(
        &mut self,
        symbol: &'static str,
        label: &str,
        launches: u64,
        submit: Duration,
        wait: Duration,
    ) {
        let group = self.0.entry(category(symbol, label)).or_default();
        group.total.add(launches, submit, wait);
        group
            .kernels
            .entry(symbol)
            .or_default()
            .add(launches, submit, wait);
    }
}

// Use the native symbol even when different HIP kernels share an operator
// label (e.g. window_gu and loan_gu). Generic projections additionally need
// the tensor encoding, since they can also consume floating point weights.
fn category(symbol: &str, label: &str) -> &'static str {
    match symbol {
        "pack_reference" | "pack_rows" | "pack_lanes" | "p16_pack" | "p16_pack_pairs" => {
            "activation_pack"
        }
        "pack_swiglu" | "pack_glu" | "pack_eh" | "norm_pack" | "norm_pack_prompt"
        | "hc_code_prompt" | "decode_gate_pack" | "p16_swiglu" => "fused_pack",
        // These pack only for some callers, which say so in the label.
        "hc_code" | "read_streams" if label.ends_with("_pack") => "fused_pack",
        "gather_d4" => "packed_gather",
        "store_kv" | "store_kv_q4" | "store_kv_nvfp4" | "gqa16_commit" => "kv_write",
        "merge_splits" | "gqa8_merge_pack" => "attention_merge",
        "attend" | "selected_attention" | "gqa8" | "gqa8_tile" | "gqa8_tile_half"
        | "gqa8_tile_fast" | "gqa8_packed" | "gqa8_v4" | "gqa8_v4_packed" | "gqa8_nvfp4"
        | "gqa8_nvfp4_packed" | "gqa16_all" | "gqa16_half" => "attention_with_kv_read",
        "project" | "project_tile" => match label.rsplit('.').next() {
            Some(enc) if enc.starts_with('Q') || enc.starts_with("IQ") => "quantized_matmul",
            _ => "other",
        },
        "project_tile_q5_hc" | "routed_iq4" | "routed_q4" | "routed_q5_gu" | "routed_q5_down"
        | "prompt_iq4" | "prompt_q4" | "prompt_q8k" | "decode_gu" | "decode_down"
        | "draft_q6_rows" | "prompt_hc_q6" | "prompt_hc_q8" => "quantized_matmul",
        _ if [
            "mmq_",
            "mmvq_",
            "project_q",
            "window_q",
            "window_gu",
            "window_down",
            "loan_gu",
            "loan_down",
            "routed_gu",
            "routed_down",
            "draft_gu",
            "draft_down",
            // FP16 rows against quantized weights, see prompt16.hip.
            "p16_q",
            "p16_expert",
            "p16_down",
            "p16_gate_up",
        ]
        .iter()
        .any(|prefix| symbol.starts_with(prefix)) =>
        {
            "quantized_matmul"
        }
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_draft_distinguishes_projection_from_selection() {
        assert_eq!(category("draft_q6_rows", ""), "quantized_matmul");
        assert_eq!(category("draft_q6_best", ""), "other");
    }

    #[test]
    fn count_physical_launches_once_even_with_aliased_labels() {
        let mut c = Costs::default();
        for (name, label, n) in [
            ("window_gu", "loan_gu", 4),
            ("loan_gu", "loan_gu", 1),
            ("project_tile", "project.foo.Q5_K", 1),
            ("project_tile", "project.foo.BF16", 1),
            ("project_tile_q5_hc", "project.foo.Q5_K", 1),
            ("pack_reference", "pack_reference", 1),
            ("read_streams", "read_streams_pack", 1),
            ("read_streams", "read_streams", 1),
            ("hc_code", "hc_code", 1),
            ("gather_d4", "gather_d4", 1),
            ("store_kv_q4", "store", 1),
            ("gqa8_tile", "attention", 1),
            ("merge_splits", "attention", 1),
            ("p16_q8_tail", "project.foo.Q8_0", 1),
            ("p16_gate_up_q4", "experts", 1),
            ("p16_pack", "p16_pack", 1),
            ("gqa8_tile_fast", "attention", 1),
        ] {
            c.record(
                name,
                label,
                n,
                Duration::from_micros(2),
                Duration::from_micros(5),
            );
        }
        assert_eq!(c.0.len(), 8);
        assert_eq!(c.0.values().map(|g| g.total.launches).sum::<u64>(), 20);
        let dot = &c.0["quantized_matmul"];
        assert_eq!(dot.total.launches, 9);
        assert_eq!(dot.kernels["window_gu"].launches, 4);
        assert_eq!(dot.kernels["window_gu"].mean_us, 1.75);
        assert_eq!(dot.total.total_us, 42.);
        assert_eq!(dot.total.mean_us, 42. / 9.);
        assert_eq!((dot.total.submit_us, dot.total.sync_us), (12., 30.));
        assert_eq!(c.0["other"].kernels["project_tile"].launches, 1);
        assert_eq!(c.0["other"].kernels["read_streams"].launches, 1);
        assert_eq!(c.0["fused_pack"].kernels["read_streams"].launches, 1);
        assert_eq!(c.0["other"].kernels["hc_code"].launches, 1);
    }
}
