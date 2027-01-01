use super::*;

#[test]
fn calibrated_marker_costs_match_projection_routes() -> Result<()> {
    let mut probe = VerifyCosts::new(2, null_mut(), super::super::Span(null_mut(), 0), 100_000);
    probe.begin(3);
    probe.groups.push(2);
    probe
        .names
        .extend(["decode_top8", "window_gu", "window_down", "mix_experts"]);
    probe.record(&[0, 200, 250, 950, 1000, 1350, 1390, 1390])?;
    let report = probe.report()?;
    assert_eq!(report["group_rows"], 4);
    assert_eq!(report["kernels"]["decode_top8"]["gpu_us"], 1.5);
    assert_eq!(report["projections"]["window_gu"]["2"]["gpu_us"], 6.5);
    assert_eq!(report["projections"]["window_down"]["2"]["gpu_us"], 3.0);
    assert_eq!(report["invalid_times"], 1);
    Ok(())
}

#[test]
fn previous_mapped_window_uses_distinct_logical_ids_per_layer() -> Result<()> {
    let mut probe = VerifyCosts::new(5, null_mut(), super::super::Span(null_mut(), 0), 1000);
    let a = [2, 3, 0, 0, 255, 64, 1, 2, 3, 4, 5, 6];
    let b = [1, 2, 0, 0, 64, 7, 1, 2, 3, 4, 5, 6];
    for (left, right) in [(a, b), (a, a), (b, b)] {
        probe.begin(2);
        probe.routes(&[left; 2], [1, 2, 3], true)?;
        probe.routes(&[right; 2], [2, 3, 4], true)?;
    }
    assert_eq!(
        probe.totals.previous_mapped_bytes,
        2 * 6 + 9 + 2 * 6 + 2 * 9
    );
    assert_eq!(probe.totals.repeated_mapped_bytes, 12);
    assert_eq!(
        probe.totals.mapped_by_layer,
        [[0, 2, 4, 0, 0, 0, 0, 0, 0], [0, 4, 2, 0, 0, 0, 0, 0, 0],]
    );
    probe.reset();
    assert!(probe.totals.mapped_by_layer.is_empty());
    probe.begin(2);
    probe.routes(&[b; 2], [1, 2, 3], true)?;
    assert_eq!(probe.totals.previous_mapped_bytes, 0);
    assert_eq!(probe.totals.repeated_mapped_bytes, 0);
    Ok(())
}

#[test]
fn mapped_reuse_is_local_to_groups_and_layers() -> Result<()> {
    let mut probe = VerifyCosts::new(3, null_mut(), super::super::Span(null_mut(), 0), 1000);
    probe.begin(5);
    assert!(probe.sampling());
    let mut a = [0u8; 12];
    a[0] = 2;
    a[1] = 129;
    a[4..].copy_from_slice(&[9, 1, 2, 3, 4, 5, 6, 251]);
    let mut b = [0u8; 12];
    b[0] = 1;
    b[1] = 4;
    b[4..].copy_from_slice(&[8, 1, 251, 3, 4, 5, 6, 7]);
    probe.routes(&[a, b, b, b, b], [2, 2, 3], true)?;
    assert_eq!(probe.groups, [3]);
    assert_eq!(probe.totals.logical_bytes, 42);
    assert_eq!(probe.totals.grouped_bytes, 21);
    assert_eq!(probe.totals.expert_routes, 40);
    assert_eq!(probe.totals.expert_groups, 18);
    assert_eq!(probe.totals.expert_runs, [10, 0, 2, 6]);
    assert_eq!(probe.totals.mapped_runs, [2, 0, 0, 1]);
    assert_eq!(probe.totals.pass_runs, [2, 0, 0, 2, 6, 0, 0, 0]);
    probe.routes(&[a, b, b, b], [1, 1, 2], false)?;
    assert_eq!(probe.groups, [3, 5]);
    assert_eq!(probe.totals.grouped_bytes, 41);
    assert_eq!(probe.totals.mapped_routes, 11);
    assert_eq!(probe.totals.expert_groups, 50);
    assert_eq!(probe.totals.mapped_groups, 8);
    assert_eq!(probe.totals.expert_runs, [42, 0, 2, 6]);
    assert_eq!(probe.totals.mapped_runs, [7, 0, 0, 1]);
    probe.begin(2);
    assert!(!probe.sampling());
    assert!(probe.groups.is_empty());
    probe.begin(3);
    probe.begin(3);
    assert!(probe.sampling());
    probe.reset();
    assert_eq!(probe.totals.windows, 0);
    assert_eq!(probe.totals.grouped_bytes, 0);
    probe.begin(8);
    probe.routes(&[a; 8], [2, 2, 3], true)?;
    assert_eq!(probe.totals.expert_runs, [0, 0, 0, 16]);
    assert_eq!(probe.totals.mapped_runs, [0, 0, 0, 4]);
    assert_eq!(probe.totals.pass_runs, [0, 0, 0, 0, 0, 0, 0, 8]);
    probe.reset();
    assert_eq!(probe.totals.pass_runs, [0; 8]);
    assert!(probe.routes(&[[255; 12]], [1; 3], true).is_err());
    b[1] = 0;
    assert!(probe.routes(&[b], [1; 3], true).is_err());
    Ok(())
}
