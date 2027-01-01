use super::*;
impl Planner<'_> {
    // Keep this subset portable. Never copy hardware, profile keys or model
    // paths into it. A lock and a command-line pin can look identical here.
    pub(super) fn diagnostics(
        &self,
        options: &Limits,
        p: &Placement,
        status: &str,
        depth: DraftDepth,
        extra_reserve: u64,
    ) -> Result<Value> {
        let b = self.budget;
        let read = |key: &str| {
            b.readings[key]
                .as_u64()
                .with_context(|| format!("missing {key}"))
        };
        let simulated = b.readings["simulated"] == true;
        let (free, source, dxgi) = if simulated {
            (read("gpu_free")?, "simulated_free", None)
        } else {
            let room = read("dxgi_budget")?
                .saturating_sub(read("dxgi_used")?)
                .saturating_sub(read("dxgi_margin")?);
            (read("hip_free")?, "hip_free", Some(room))
        };
        let cap_source = match options.gpu_mib {
            None => "automatic",
            Some(_) if matches!(status, "applied" | "overridden" | "replanned") => {
                "profile_or_user"
            }
            Some(_) => "user",
        };
        let host_free = read("host_free")?;
        let host_room = host_free.saturating_sub(b.host_headroom);
        let host_cap = options.host_mib.map(mib).transpose()?;
        let host_limit = host_room.min(host_cap.unwrap_or(u64::MAX));
        // Preserve ties. The additional server reserve is deducted after
        // applying the host limit and can saturate a small budget to zero.
        let limiting = |limit, inputs: &[(&'static str, Option<u64>)]| {
            inputs
                .iter()
                .filter_map(|&(name, n)| (n == Some(limit)).then_some(name))
                .collect::<Vec<_>>()
        };
        let gpu_limits = limiting(
            b.gpu_available,
            &[
                ("cap", Some(b.gpu_cap)),
                (source, Some(free)),
                ("dxgi", dxgi),
            ],
        );
        let host_limits = limiting(
            host_limit,
            &[("cap", host_cap), ("free_after_headroom", Some(host_room))],
        );
        let experts_source = if self.fixed.is_none() {
            if p.balance.is_some() {
                "balanced"
            } else {
                "planner"
            }
        } else if options.gpu_experts.is_none() {
            "profile"
        } else if status == "default" {
            // default_on_miss discards the panel after resolving a count.
            "default_or_fixed"
        } else if options
            .profile
            .tuning
            .as_ref()
            .is_some_and(|t| t["gpu_experts"].is_array())
        {
            "tuning"
        } else {
            "fixed"
        };
        Ok(json!({
            "schema": 1, "units": "bytes", "mode": if simulated { "simulated" } else { "live" },
            "profile_status": if simulated { "skipped_simulation" } else { status },
            "gpu": {"cap": b.gpu_cap, "cap_source": cap_source, "free": free,
                "dxgi_available": dxgi, "available": b.gpu_available, "limiting": gpu_limits},
            "host": {"free": host_free, "headroom": b.host_headroom, "cap": host_cap,
                "extra_reserve": extra_reserve, "available": b.host_available, "limiting": host_limits},
            "effective": {"ctx": options.ctx, "kv_k": p.kernels.kv_v.key(), "kv_v": p.kernels.kv_v,
                "speculation": depth.mode(options), "threads": self.threads,
                "prefill_tile": p.reserve.prefill_tile, "ple_queue_depth": p.ple_queue_depth,
                "gpu_experts": p.gpu_experts, "cpu_experts": p.cpu_experts,
                "experts_source": experts_source, "balanced": p.balance.is_some(),
                "dedicated_experts": p.balance.map_or(0, |split| split.dedicated_slots)},
        }))
    }
}
