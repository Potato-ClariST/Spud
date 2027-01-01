use super::*;

pub(super) fn record_prefill(
    report: &mut serde_json::Value,
    traffic: Option<([usize; 6], [usize; 6])>,
) {
    if let Some((start, end)) = traffic {
        let [triples, pairs, bytes, transfers, copies, replica_bytes] =
            std::array::from_fn(|i| end[i] - start[i]);
        report["prefill_stream"] = serde_json::json!({
            "triples": triples, "pairs": pairs, "weight_bytes": bytes,
            "transfers": transfers, "copies": copies, "replica_bytes": replica_bytes
        });
    }
}

impl Worker {
    pub(super) fn publish_metrics(&self, reply: &Reply, report: &mut serde_json::Value) {
        report["basin_kv"] = self.rt.cache.basin.is_some().into();
        // Emit the complete inference record before the terminal frame. A
        // client can shut down the server as soon as it receives that frame.
        reply.publish_report(report);
        self.note(format_args!("Metrics {report}"));
        if let Some(b) = &self.rt.cache.basin
            && std::env::var_os("SPUD_BASIN_STATS").is_some()
        {
            b.statistics();
        }
    }

    /// Capped tuning turns report through their own progress lines.
    pub(super) fn note(&self, line: std::fmt::Arguments<'_>) {
        if self.decode_cap.is_none() {
            eprintln!("{line}");
        }
    }

    pub(super) fn report_runtime(
        &mut self,
        report: &mut serde_json::Value,
        reply: &Reply,
        decode_s: Option<f64>,
        lookup: bool,
        _speculative: bool,
        gpu_sampling: bool,
    ) -> Result<()> {
        if let Some(probe) = &self.rt.gpu.diagnostics.verify_costs {
            report["verify_costs"] = probe.borrow().report()?;
        }
        if let Some(probe) = &self.rt.gpu.diagnostics.prefill_costs {
            report["prefill_costs"] = probe.borrow().report()?;
        }
        if let Some(costs) = &self.rt.gpu.diagnostics.host_costs {
            report["host_costs"] = serde_json::to_value(costs.take())?;
        }
        report["expert_calls"] =
            serde_json::json!({"cpu":self.rt.cpu_calls,"gpu":self.rt.gpu_calls});
        report["gpu_sampling"] = gpu_sampling.into();
        if let Some(spans) = self.rt.gpu.policy.delta_tails {
            report["delta_reclaimed_bytes"] = spans.iter().map(|s| s.size()).sum::<usize>().into();
        }
        report["ctx"] = self.rt.cache.ctx.into();
        if self.rt.gpu.policy.paired_mmq
            || self.rt.gpu.policy.split_mmq
            || self.rt.gpu.policy.indexed_mmq
        {
            let [pairs, wide, adaptive] = self.rt.gpu.diagnostics.mmq_rows.get();
            report["expert_mmq"] = serde_json::json!({
                "pairs":pairs, "fixed_64_rows":wide, "adaptive_rows":adaptive,
                "split":self.rt.gpu.policy.split_mmq, "indexed":self.rt.gpu.policy.indexed_mmq,
                "scheduled_rows":if self.rt.gpu.policy.split_mmq {adaptive} else {wide}
            });
        }
        report["rolling_experts"] = self.rt.rolling_experts.into();
        if self.rt.window_cache {
            report["window_cache"] = serde_json::to_value(&self.rt.cache_stats)?;
        }
        report["startup_min_gpu_gb_s"] = self.bandwidth.min_gpu_gb_s.into();
        // Logical expert bytes include rejected verification rows. The
        // elapsed time includes compute, so this is not PCIe utilization.
        if let Some(probe) = self.bandwidth.mapped_gb_s
            && let Some(decode_s) = decode_s
        {
            report["mapped_read"] = serde_json::json!({
                "startup_probe_gb_s": probe,
                "decode_logical_gb_s": self.rt.mapped_bytes as f64 / decode_s / 1e9,
                "startup_head_to_peak": self.bandwidth.head_ratio,
            });
        }
        if let Some(cost) = &self.rt.gpu.diagnostics.q8_cost {
            report["q8_prompt"] = serde_json::to_value(&*cost.borrow())?;
            report["q8_prompt"]["sharing_enabled"] = self.rt.gpu.quant.is_some().into();
        }
        report["prompt_kernels"] = if self.rt.gpu.policy.prompt16 {
            "fp16"
        } else {
            "q8"
        }
        .into();
        report["images"] = self.rt.gpu.images.len().into();
        if let Some(vision) = &reply.vision {
            report["vision"] = serde_json::to_value(vision)?;
        }
        report["prefill_tile"] = self.rt.tile.into();
        report["gpu_experts"] = self.gpu_experts.into();
        report["threads"] = self.rt.pool.current_num_threads().into();
        report["ple_queue_depth"] = self
            .rt
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .reader()
            .depth
            .into();
        report["configured_depth"] = self.mode.into();
        if let Some(ngram) = self.ngram.as_ref().filter(|_| lookup) {
            report["ngram"] = serde_json::to_value(&ngram.stats)?;
            report["refreshed"] = ngram.stats.refreshed.into();
            report["refresh_s"] = ngram.stats.refresh_s.into();
        }
        #[cfg(feature = "dflash-eval")]
        if let Some(flash) = self.flash.as_ref().filter(|_| _speculative) {
            report["dflash2"] = serde_json::to_value(&flash.stats)?;
            report["refreshed"] = flash.stats.refreshed.into();
            report["refresh_s"] = flash.stats.refresh_s.into();
        }
        Ok(())
    }
}

#[cfg(feature = "matrix-trial")]
impl Worker {
    pub(super) fn prompt_hits(&self, counts: Option<&[Vec<u32>]>) {
        if !residency::Heat::tracing() {
            return;
        }
        let Some(counts) = counts else {
            return;
        };
        let mut resident = 0u64;
        let mut routes = 0u64;
        for (layer, hits) in self.rt.weights.layers.iter().zip(counts) {
            let Some(w) = layer.decode else {
                return;
            };
            for (id, &n) in hits.iter().enumerate() {
                let slot = layer.slots.as_ref().map_or(id, |s| s[id] as usize);
                routes += u64::from(n);
                if slot < w.first {
                    resident += u64::from(n);
                }
            }
        }
        self.note(format_args!(
            "Prompt slots {}",
            serde_json::json!({
                "resident":resident, "routes":routes,
                "counts_sha256":direct::token_digest(&counts.concat())
            })
        ));
    }

    pub(super) fn finish_counts(&mut self) {
        if residency::Heat::tracing()
            && let Some(rows) = self.rt.heat.as_ref().and_then(|h| h.committed.as_ref())
        {
            self.note(format_args!(
                "Decode counts {}",
                direct::token_digest(&rows.concat())
            ));
        }
        if let Some(h) = &mut self.history {
            h.finish(self.rt.heat.as_mut());
        } else if let Some(heat) = &mut self.rt.heat {
            heat.committed = None;
        }
    }
}
