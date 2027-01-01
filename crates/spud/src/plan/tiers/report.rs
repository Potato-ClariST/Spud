//! Validate backend options and describe a live or simulated placement.
use super::*;

pub(in crate::plan) fn report(
    pack: &dyn spud_reference::WeightSource,
    args: &Options,
    report: &mut Value,
) -> Result<()> {
    let l = &args.limits;
    let spec = pack.spec();
    ensure!(
        (!l.lookup()
            || l.ngram
                && (spec.dense_rules.is_some() || spec.is_nemochonk() && spec.mtp.is_none()))
            && !args.depth.enabled()
            && !l.balance_experts
            && !l.map_embedding
            && l.gpu_experts
                .is_none_or(|n| n as usize <= spec.expert_count()),
        "unsupported dense options"
    );
    let native = spec.dense_rules.is_some() || spec.is_nemochonk();
    if spec.dense_rules.is_some() {
        ensure!(
            l.kernels.kv_v == KvValue::Q8 && l.kv_k == "q8",
            "dense backend requires Q8/Q8"
        );
        check_dense(pack)?;
    } else if spec.is_nemochonk() {
        ensure!(
            l.kernels.kv_v == KvValue::Q8 && l.kv_k == "q8",
            "nemochonk backend requires Q8/Q8"
        );
        check_nemochonk(pack)?;
    }
    let sim = args.simulate_gpu_mib.zip(args.simulate_host_mib);
    let (limits, budget) = if sim.is_some() || native {
        let b = Budgets::new(l, sim)?;
        let mapped = shared_limit(
            &b.readings,
            b.host_available,
            l.mapped_mib,
            args.simulate_shared_mib.map(mib).transpose()?,
        )?;
        (
            Budget {
                gpu: b.gpu_available,
                host: b.host_available,
                mapped,
            },
            json!(b),
        )
    } else {
        let budget = cpu_budget(l)?;
        (
            budget,
            json!({"host_available":budget.host,"gpu_available":0,"readings":{"simulated":false}}),
        )
    };
    let inv = Inventory::from_source(pack)?;
    let cpu = sim.is_none() && !native;
    let (placement, tile) = place_auto(spec, &inv, l, limits, cpu, cache_percent(spec, cpu)?)?;
    let execution = if sim.is_some() {
        "tier simulation"
    } else if spec.is_nemochonk() {
        "nemochonk-hip"
    } else if native {
        "dense-hip"
    } else {
        "cpu-reference"
    };
    *report = json!({"schema":1,"units":"bytes","model":spec.family_id,"spec":spec,"ctx":l.ctx,"fits":true,
        "budget":budget,"tiers":limits,"placement":placement,"total_weights":placement.weights.total()?,
        "audit":placement.audit,
        "kv_k":l.kv_k,"kv_v":l.kernels.kv_v,"prefill_chunk":tile,
        "speculation":"off","execution":execution});
    if spec.is_nemochonk() && spec.mtp.is_some() {
        report["speculation"] = json!({"kind":"companion","depth":l.nc_depth});
    }
    if l.ngram {
        report["speculation"] = json!({"kind":"ngram","max_proposals":2});
    }
    if l.draft_gpu > 0 {
        report["speculation"] = json!({"kind":"dflash2","gpu_bytes":l.draft_gpu,"max_proposals":2});
    }
    if l.mmproj.is_some() {
        report["vision"] = json!({"external":true,"permanent_gpu_bytes":0});
    }
    if args.audit_memory {
        report["memory_audit"] = placement.audit;
    }
    Ok(())
}
