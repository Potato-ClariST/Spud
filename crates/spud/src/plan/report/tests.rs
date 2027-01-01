use super::*;
use clap::Parser;

fn fixture() -> (Limits, Weights, Budgets) {
    let args = [
        "spud",
        "plan",
        "--model",
        "x",
        "--ctx",
        "4096",
        "--gpu-experts",
        "1024",
        "--device-routing",
        "--fused-decode",
        "--stream-experts",
    ];
    let crate::Command::Plan(options) = crate::Cli::try_parse_from(args).unwrap().command else {
        unreachable!()
    };
    let weights = Weights {
        experts: (COUNT * balance::TRIPLE) as u64,
        prefix: (0..=COUNT).map(|i| (i * balance::TRIPLE) as u64).collect(),
        largest_triple: balance::TRIPLE as u64,
        ..Default::default()
    };
    let budget = Budgets {
        readings: Value::Null,
        gpu_cap: u64::MAX,
        gpu_available: u64::MAX,
        host_headroom: 0,
        host_available: u64::MAX,
    };
    (options.limits, weights, budget)
}

fn planner<'a>(l: &Limits, weights: &'a Weights, budget: &'a Budgets) -> Planner<'a> {
    Planner {
        kernels: l.kernels,
        cpu_activations: l.cpu_activations,
        weights,
        budget,
        chunk: l.prefill_chunk,
        threads: 8,
        fixed: l.gpu_experts.map(|n| n as usize),
    }
}

#[test]
fn tuning_failure_audits_the_trial_budget_only_when_requested() -> Result<()> {
    use clap::CommandFactory;
    use spud_format::layout::{Encoding, Layout};
    let (mut l, _, mut b) = fixture();
    l.gpu_experts = None;
    l.profile.status = "tuning";
    l.profile.key = Some("trial-key".into());
    let depth = DraftDepth {
        two: true,
        ..Default::default()
    };
    let tensors: Vec<_> = (0..=40)
        .map(|i| Tensor {
            name: format!("blk.{i}.weight"),
            role: if i == 40 { Role::Mtp } else { Role::Expert },
            stored_bytes: if i == 40 {
                MIB
            } else {
                256 * balance::TRIPLE as u64
            },
            dims: vec![],
            encoding: Encoding::Q4_K,
            layout: Layout::BlockLe,
            offset: 0,
            source: 0,
            sha256: String::new(),
        })
        .collect();
    let mut w = Weights::from_tensors(&tensors)?;
    w.active_mtp = std::mem::take(&mut w.inactive_mtp);
    let gib = 1024 * MIB;
    b.gpu_cap = 15 * gib;
    b.gpu_available = 14 * gib;
    b.host_headroom = 2 * gib;
    b.host_available = 4 * gib - balance::host_overhead(true);
    b.readings = json!({"hip_free":16*gib,"dxgi_budget":16*gib,"dxgi_used":0,
            "dxgi_margin":2*gib,"host_free":6*gib});
    let q = planner(&l, &w, &b);
    let p = q.place(l.ctx);
    assert!(p.host_deficit > 0);
    let alternatives = [json!({"ctx":2048,"prefill_chunk":128})];
    let failure = |args: &clap::ArgMatches| {
        q.tuning_memory_report(&l, depth, args, &p, &tensors, &alternatives)
    };
    let plan = |audit: bool| {
        crate::Cli::command().try_get_matches_from(
            ["spud", "plan", "--model", "x", "--json"]
                .into_iter()
                .chain(audit.then_some("--audit-memory")),
        )
    };
    let plain = failure(plan(false)?.subcommand().unwrap().1)?;
    let bench = clap::Command::new("bench").try_get_matches_from(["bench"])?;
    assert_eq!(plain, failure(&bench)?);
    assert_eq!(plain["error"], "tuning_memory");
    assert_eq!(plain["fits"], false);
    assert_eq!(plain["schema"], 1);
    assert_eq!(plain["alternatives"], json!(alternatives));
    assert_eq!(plain["placement"]["host_deficit"], p.host_deficit);

    let mut audited = failure(plan(true)?.subcommand().unwrap().1)?;
    let d = &audited["diagnostics"];
    assert_eq!(d["profile_status"], "tuning");
    assert_eq!(d["effective"]["speculation"], "mtp-2");
    assert_eq!(d["gpu"]["available"], 14 * gib);
    assert_eq!(d["gpu"]["limiting"], json!(["dxgi"]));
    assert_eq!(d["host"]["extra_reserve"], balance::host_overhead(true));
    assert_eq!(audited["memory_audit"]["matches"], true);
    assert_eq!(
        audited["memory_audit"]["totals"]["host_required"],
        p.host_required
    );
    let fields = audited.as_object_mut().unwrap();
    fields.remove("diagnostics");
    fields.remove("memory_audit");
    assert_eq!(audited, plain);
    Ok(())
}

#[test]
fn simulated_limits_distinguish_caps_and_exclude_identifiers() -> Result<()> {
    let (mut l, w, _) = fixture();
    l.model = "private-model-path".into();
    l.profile.key = Some("private-profile-key".into());
    l.gpu_mib = Some(32768);
    l.host_mib = Some(30720);
    l.balance_experts = true;
    l.dedicated_experts = Some(7);
    let mut b = Budgets::new(&l, Some((16384, 32768)))?;
    let extra = balance::host_overhead(false);
    b.host_available -= extra;
    let q = planner(&l, &w, &b);
    let p = q.finish(q.place(l.ctx), &l, l.ctx, l.ctx, false)?;
    let d = q.diagnostics(&l, &p, "", DraftDepth::default(), extra)?;
    assert!(!d.to_string().contains("private"));
    assert_eq!(d["mode"], "simulated");
    assert_eq!(d["profile_status"], "skipped_simulation");
    assert_eq!(d["gpu"]["cap_source"], "user");
    assert_eq!(d["gpu"]["limiting"], json!(["simulated_free"]));
    assert_eq!(d["gpu"]["dxgi_available"], Value::Null);
    assert_eq!(d["host"]["limiting"], json!(["cap", "free_after_headroom"]));
    assert_eq!(d["host"]["available"], 30720 * MIB - extra);
    assert_eq!(d["effective"]["experts_source"], "fixed");
    assert_eq!(d["effective"]["dedicated_experts"], 7);
    l.gpu_experts = None;
    l.dedicated_experts = None;
    let q = planner(&l, &w, &b);
    let p = q.finish(q.place(l.ctx), &l, l.ctx, l.ctx, false)?;
    let d = q.diagnostics(&l, &p, "", DraftDepth::default(), extra)?;
    assert_eq!(d["effective"]["experts_source"], "balanced");
    Ok(())
}

#[test]
fn live_diagnostics_keep_ties_and_explain_replanning() -> Result<()> {
    let (mut l, w, mut b) = fixture();
    l.gpu_mib = Some(4096);
    l.gpu_experts = None;
    l.profile.experts = Some(4096);
    b.gpu_cap = 4096 * MIB;
    b.gpu_available = 2048 * MIB;
    b.readings = json!({"hip_free":2048 * MIB,"dxgi_budget":4096 * MIB,
            "dxgi_used":1536 * MIB,"dxgi_margin":512 * MIB,"host_free":u64::MAX,
            "name":"private-device"});
    let depth = DraftDepth::default();
    let mut q = planner(&l, &w, &b);
    q.fixed = Some(4096);
    let d = q.diagnostics(&l, &q.place(l.ctx), "applied", depth, 0)?;
    assert_eq!(d["effective"]["experts_source"], "profile");
    q.fixed = None;
    let d = q.diagnostics(&l, &q.place(l.ctx), "replanned", depth, 0)?;
    assert!(!d.to_string().contains("private"));
    assert_eq!(d["profile_status"], "replanned");
    assert_eq!(d["gpu"]["cap_source"], "profile_or_user");
    assert_eq!(d["gpu"]["limiting"], json!(["hip_free", "dxgi"]));
    assert_eq!(d["effective"]["experts_source"], "planner");
    b.readings["dxgi_used"] = json!(u64::MAX);
    b.gpu_available = 0;
    l.gpu_mib = None;
    let q = planner(&l, &w, &b);
    let d = q.diagnostics(&l, &q.place(l.ctx), "replanned", depth, 0)?;
    assert_eq!(d["gpu"]["limiting"], json!(["dxgi"]));
    assert_eq!(d["gpu"]["cap_source"], "automatic");
    Ok(())
}

#[test]
fn elastic_profile_checks_both_overrides_without_widening_manual_tiles() {
    let (mut l, ..) = fixture();
    for (ctx, chunk) in [(64, 512), (4096, 64), (128, 128)] {
        l.ctx = ctx;
        l.prefill_chunk = chunk;
        for status in ["applied", "overridden", "default", "tuning"] {
            l.profile.status = status;
            assert_eq!(check_elastic_tile(&l).is_ok(), ctx.min(chunk) >= 128);
        }
        l.profile.status = "manual";
        assert!(check_elastic_tile(&l).is_ok());
        l.balance_experts = true;
        assert_eq!(check_elastic_tile(&l).is_ok(), ctx.min(chunk) >= 128);
        l.balance_experts = false;
    }
}

#[test]
fn verifier_minimums_bound_both_suggestions() {
    let (l, mut w, mut b) = fixture();
    for (mtp, lookup, wide, ctx, tile) in [
        (true, false, false, 4, 3),
        (false, true, false, 3, 3),
        (false, true, true, 6, 6),
        (true, false, true, 6, 6),
    ] {
        w.active_mtp = u64::from(mtp) * MIB;
        w.ngram = lookup;
        w.wide_draft = wide;
        b.gpu_available = Planner {
            chunk: tile,
            ..planner(&l, &w, &b)
        }
        .place(l.ctx)
        .gpu_required;
        let changes = planner(&l, &w, &b).alternatives(&l, None, false);
        assert!(changes.contains(&json!({"prefill_chunk": tile})));

        b.gpu_available = planner(&l, &w, &b).place(ctx - 1).gpu_required;
        let changes = planner(&l, &w, &b).alternatives(&l, None, false);
        assert!(changes.iter().all(|v| v.get("ctx").is_none()));
    }
}

#[test]
fn balanced_retry_preserves_protected_range() {
    let (mut l, w, mut b) = fixture();
    l.balance_experts = true;
    b.gpu_available = planner(&l, &w, &b).place(512).gpu_required;
    let plan = planner(&l, &w, &b);
    assert!(
        plan.alternatives(&l, Some(512), false)
            .contains(&json!({"ctx":512}))
    );
    let changes = plan.alternatives(&l, Some(513), false);
    assert!(changes.iter().all(|v| v.get("ctx").is_none()));
    assert!(changes.contains(&json!({"prefill_chunk":128})));
}

#[test]
fn retry_charges_mirrors_and_respects_their_lower_bound() {
    let (mut l, w, mut b) = fixture();
    l.mirror_from = Some(0);
    let original = planner(&l, &w, &b).place(l.ctx);
    b.host_available = original.host_required;
    assert!(planner(&l, &w, &b).alternatives(&l, None, false).is_empty());

    b.host_available = u64::MAX;
    b.gpu_available = original.gpu_required - 1;
    let plan = planner(&l, &w, &b);
    let retry = json!({"gpu_experts":1023});
    assert!(plan.alternatives(&l, None, false).contains(&retry));
    l.mirror_from = Some(1024);
    assert!(!plan.alternatives(&l, None, false).contains(&retry));
}

#[test]
fn tight_card_reserves_spill_before_choosing_experts_and_context() -> Result<()> {
    let (mut l, mut w, mut b) = fixture();
    w.active_mtp = MIB;
    let full = planner(&l, &w, &b).place(l.ctx);
    b.gpu_available = full.gpu_required;
    w.shared = Some(spill::Shared {
        physical: Some(12 * 1024 * MIB),
        weights: 0,
    });
    let fixed = planner(&l, &w, &b);
    assert!(!fixed.place(l.ctx).fits());
    let fit = fixed.largest_fit(l.ctx);
    assert!(fit > 0 && fit < l.ctx);
    assert!(fixed.place(fit).fits());
    assert!(!fixed.place(fit + 1).fits());
    l.gpu_experts = None;
    let p = planner(&l, &w, &b).place(l.ctx);
    assert!(p.fits() && p.gpu_experts < full.gpu_experts);
    assert!(p.spill_device >= 3 * 8 * w.largest_triple + 3 * 256 * 8);
    assert_eq!(p.reserve.host_staging, p.reserve.expert_staging);
    assert_eq!(
        p.host_required,
        full.host_required + full.gpu_expert_bytes - p.gpu_expert_bytes
            + p.spill_host
            + p.reserve.host_staging
            - full.reserve.host_staging
    );
    b.host_available = p.host_required - 1;
    assert!(!planner(&l, &w, &b).place(l.ctx).fits());
    Ok(())
}

#[test]
fn shared_budget_includes_rings_and_mailboxes() {
    let (l, mut w, b) = fixture();
    let cap = 3 * 1024 * MIB;
    w.shared = Some(spill::Shared {
        physical: Some(cap),
        weights: cap,
    });
    let p = planner(&l, &w, &b).place(l.ctx);
    let reserved = p.reserve.host_staging
        + p.spill_host
        + (p.reserve.prefill_tile + 1) * EXCHANGE_FLOATS * 4
        + 40 * 3 * 8 * 4;
    assert_eq!(p.shared_required, p.weight_tiers.mapped + reserved);
    assert!(p.shared_required <= cap);
    assert!(p.shared_required + w.largest_triple > cap);
    w.shared = Some(spill::Shared {
        physical: Some(reserved - 1),
        weights: u64::MAX,
    });
    let p = planner(&l, &w, &b).place(l.ctx);
    assert!(!p.fits());
    assert_eq!(p.shared_deficit, 1);
}

#[cfg(feature = "dflash-eval")]
#[test]
fn dflash_spill_can_stage_the_full_window() {
    let (l, mut w, b) = fixture();
    w.dflash = Some(crate::resident::dflash::PINNED_BYTES as u64);
    w.shared = Some(spill::Shared {
        physical: Some(4 * 1024 * MIB),
        weights: 0,
    });
    let p = planner(&l, &w, &b).place(l.ctx);
    assert!(
        p.spill_device
            >= crate::resident::dflash::WIDTH as u64 * 8 * w.largest_triple + 3 * 256 * 8
    );
}
