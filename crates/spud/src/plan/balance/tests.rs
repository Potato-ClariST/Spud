use super::*;

fn fixture(
    value: KvValue,
    ctx: u64,
    end: u64,
    host: u64,
    cap: u64,
    fixed: Option<usize>,
) -> Placement {
    let weights = Weights {
        decoder: 2048 * MIB,
        experts: COUNT as u64 * TRIPLE as u64,
        prefix: (0..=COUNT).map(|i| (i * TRIPLE) as u64).collect(),
        largest_triple: TRIPLE as u64,
        active_mtp: 593886208,
        ..Default::default()
    };
    let budget = Budgets {
        readings: Value::Null,
        gpu_cap: 12288 * MIB,
        gpu_available: cap,
        host_available: host,
        host_headroom: DEFAULT_HOST_HEADROOM_MIB * MIB,
    };
    let planner = Planner {
        kernels: Kernels {
            rdna4: true,
            stream_experts: true,
            device_routing: true,
            fused_decode: true,
            kv_v: value,
            ..Default::default()
        },
        cpu_activations: CpuActivations::Q8K,
        weights: &weights,
        budget: &budget,
        chunk: 4096,
        threads: 8,
        fixed,
    };
    planner.balanced(ctx, end, false, planner.place(ctx))
}

#[test]
fn protected_range_and_format_change_the_split_without_losing_capacity() {
    let cap = 12288 * MIB;
    for (fmt, slots) in [
        (KvValue::Q8, 830),
        (KvValue::Q4, 630),
        (KvValue::Nvfp4, 440),
    ] {
        let half = fixture(fmt, 262144, 131584, u64::MAX, cap, None);
        let full = fixture(fmt, 262144, 262144, u64::MAX, cap, None);
        let a = half.balance.unwrap();
        let b = full.balance.unwrap();
        assert_eq!(
            (a.kv_slots, a.index_slots, a.scratch_slots),
            (slots, 90, 471)
        );
        assert_eq!((b.kv_slots, b.index_slots, b.scratch_slots), (0, 0, 471));
        assert!(b.dedicated_slots > a.dedicated_slots);
        assert_eq!(
            half.gpu_experts + a.dedicated_slots,
            full.gpu_experts + b.dedicated_slots
        );
        assert_eq!(full.gpu_required, half.gpu_required);
        assert_eq!(full.reserve.mtp_cache, 318767616);
        assert!(full.fits() && b.gpu_slack >= SLACK && b.gpu_slack < SLACK + TRIPLE as u64);
        assert_eq!(
            full.host_required - half.host_required,
            b.dedicated_bytes - a.dedicated_bytes
        );
        let override_plan = fixture(fmt, 262144, 262144, u64::MAX, cap, Some(3270));
        assert_eq!(override_plan.gpu_experts, 3270);
        assert!(override_plan.balance.unwrap().explicit);
        assert_eq!(override_plan.balance.unwrap().dedicated_bytes, 0);
    }
}

#[test]
fn host_backing_limits_slack_and_explicit_deficits_stay_visible() {
    let cap = 12288 * MIB;
    let full = |host, cap, fixed| fixture(KvValue::Q4, 262144, 262144, host, cap, fixed);
    let a = full(u64::MAX, cap, None);
    let max =
        (a.gpu_expert_bytes + a.balance.unwrap().dedicated_bytes + a.balance.unwrap().gpu_slack)
            / TRIPLE as u64;
    let min_host = full(u64::MAX, cap, Some(max as usize)).host_required;
    let tight = full(min_host, cap, None);
    assert!(tight.fits());
    assert_eq!(tight.gpu_experts, max as usize);
    assert_eq!(tight.balance.unwrap().dedicated_slots, 0);
    assert_eq!(full(min_host - 1, cap, None).host_deficit, 1);
    assert_eq!(
        full(u64::MAX, cap, Some(max as usize + 1)).gpu_experts,
        max as usize + 1
    );
    assert!(!full(u64::MAX, cap, Some(max as usize + 1)).fits());
    assert!(!full(u64::MAX, 1, None).fits());
}

#[test]
fn pinned_split_keeps_gpu_bytes_and_charges_host_backing() {
    let plan = |experts, cap| fixture(KvValue::Q4, 262144, 33280, u64::MAX, cap, Some(experts));
    let control = plan(4022, u64::MAX);
    let mut split = plan(3745, control.gpu_required);
    split.reserve_dedicated(277).unwrap();
    assert!(split.fits());
    assert_eq!(control.gpu_required, split.gpu_required);
    assert_eq!(
        split.host_required - control.host_required,
        277 * TRIPLE as u64
    );
    assert_eq!(split.balance.unwrap().gpu_slack, 0);
    assert!(split.reserve_dedicated(1).is_err());
    let mut tight = plan(3745, control.gpu_required - 1);
    tight.reserve_dedicated(277).unwrap();
    assert_eq!(tight.gpu_deficit, 1);
    assert!(!tight.fits());
    assert!(plan(COUNT, u64::MAX).reserve_dedicated(1).is_err());
}

#[test]
fn odd_context_and_pooled_tail() {
    let p = fixture(KvValue::Q4, 262147, 131585, u64::MAX, 12288 * MIB, None);
    let b = p.balance.unwrap();
    assert_eq!(
        b.index_slots,
        10 * ((262147 / 4 - 131585usize.div_ceil(4)) * 512 / TRIPLE)
    );
    assert_eq!(slot_count(8, TRIPLE, 0), 0);
    assert_eq!(slot_count(8, TRIPLE + 8, 8), 1);
    assert_eq!(slot_count(0, TRIPLE + 15, 1), 0);
    assert_eq!(slot_count(0, 16, 17), 0);
}
