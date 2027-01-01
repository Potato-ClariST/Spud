use super::*;
#[test]
fn staging_distinguishes_traffic_from_sampled_capacity() -> Result<()> {
    let mut p = Profile::default();
    p.begin(false, 128);
    p.staging(80, 200, 80, 75)?;
    p.staging(90, 200, 170, 45)?;
    p.staging(90, 200, 90, 0)?;
    for (ring, held, pending) in [(100, 100, 0), (200, 201, 0), (200, 55, 56), (200, 0, 0)] {
        assert!(p.staging(1, ring, held, pending).is_err());
    }
    let s = &p.prefill.staging;
    assert_eq!((s.samples, s.uploaded_bytes), (3, 260));
    assert_eq!((s.peak_held_bytes, s.peak_pending_copy_bytes), (170, 75));
    p.begin(true, 1);
    assert_eq!(p.decode.staging.samples, 0);
    Ok(())
}

#[test]
fn q8_report_prices_each_tile_at_its_actual_length() {
    let mut p = Profile::default();
    let mut request = PackReport::default();
    for (rows, consumers, us) in [(65, 3, 1.0), (128, 2, 2.0), (17, 1, 3.0)] {
        p.begin(false, rows);
        p.q8_prompt(rows, consumers, us);
        request.record(rows, consumers, us);
    }
    assert_eq!(request.totals.packs, 3);
    assert_eq!(request.totals.consumers, 6);
    assert_eq!(request.saved_packs, 3);
    assert_eq!(request.saved_input_bytes, (2 * 65 + 128) * 2048 * 4);
    assert_eq!(request.saved_packed_bytes, (2 * 65 + 128) * 64 * 36);
    assert_eq!(request.pack_host_us, 6.0);
    p.begin(true, 1);
    assert!(p.decode.q8_tiles.is_empty());
    assert_eq!(p.prefill.q8_tiles.len(), 3);
    assert_eq!(p.prefill.q8_tiles[0].report.saved_packs, 2);
    assert_eq!(
        p.prefill.q8_tiles[1].report.saved_input_bytes,
        128 * 2048 * 4
    );
    assert_eq!(p.prefill.q8_tiles[2].report.saved_packs, 0);
}

#[test]
fn q8_prompt_counts_packs_once_per_phase() {
    let mut p = Profile::default();
    p.begin(false, 65);
    for _ in 0..3 {
        p.q8_prompt(65, 1, 1.0);
    }
    let separate = &p.prefill.q8_prompt;
    assert_eq!((separate.packs, separate.consumers), (3, 3));
    assert_eq!(separate.input_elements, 3 * 65 * 2048);
    assert_eq!(separate.input_bytes, 3 * 65 * 2048 * 4);
    assert_eq!(separate.packed_bytes, 3 * 65 * 64 * 36);
    assert_eq!(separate.max_scratch_bytes, (65 + 64) * 64 * 36);

    p.begin(true, 65);
    p.q8_prompt(65, 3, 2.0);
    let shared = &p.decode.q8_prompt;
    assert_eq!((shared.packs, shared.consumers), (1, 3));
    assert_eq!(shared.input_bytes * 3, p.prefill.q8_prompt.input_bytes);
    assert_eq!(shared.packed_bytes * 3, p.prefill.q8_prompt.packed_bytes);
    assert_eq!(
        shared.max_scratch_bytes,
        p.prefill.q8_prompt.max_scratch_bytes
    );
}

#[test]
fn trace_restores_rank_and_expert_ids() {
    let routes = [
        0, 2, 3, 4, 9, 13, 20, 255, 256, 257, 258, 259, 260, 261, 262, 263,
    ];
    let mut mix = [0.; 32];
    mix[8..16].copy_from_slice(&[7., 3., 4., 5., 6., 2., 0., 1.]);
    mix[24..].copy_from_slice(&[12., 8., 9., 10., 11., 15., 14., 13.]);
    let row = RouteTrace::capture(13, 4096, 5, &routes, &mix);
    assert_eq!(
        row.ids,
        [255, 4, 9, 13, 20, 3, 0, 2, 4, 0, 1, 2, 3, 7, 6, 5]
    );
}

#[test]
fn group_interval_counts_only_its_own_launches_and_wait() {
    use std::time::Duration;
    let mut p = Profile::default();
    p.begin(false, 128);
    p.layer("7".into());
    let start = Instant::now();
    p.interval(
        "group.test",
        start,
        start + Duration::from_micros(9),
        start + Duration::from_micros(12),
        2,
    );
    let m = &p.prefill.operators["7"]["group.test"];
    assert_eq!((m.calls, m.launches), (1, 2));
    assert_eq!((m.host_us, m.submit_us, m.sync_us), (12., 9., 3.));
}

#[test]
fn submission_only_excludes_completion() {
    let mut p = Profile::default();
    p.begin(true, 1);
    let submitted = Instant::now();
    p.kernel(
        c"mmvq_q8",
        "project",
        1,
        submitted - std::time::Duration::from_millis(1),
        submitted,
    );
    let m = &p.decode.operators["input"]["project"];
    assert_eq!(m.host_us, m.submit_us);
    assert_eq!(m.submit_us, 1000.);
    assert_eq!(m.sync_us, 0.);
    let json = serde_json::to_value(&p.decode).unwrap();
    let cost = &json["kernel_costs"]["quantized_matmul"];
    assert_eq!(cost["launches"], 1);
    assert_eq!(cost["submit_us"], 1000.);
    assert_eq!(cost["sync_us"], 0.);
}

#[test]
fn separate_phases_and_layers() {
    let mut p = Profile::default();
    for (decode, n) in [(false, 4), (true, 1)] {
        p.begin(decode, n);
        p.layer("7".into());
        p.host("router.d2h", Instant::now(), 1024);
        p.layer("8".into());
        p.host("router.d2h", Instant::now(), 512);
    }
    assert_eq!(p.prefill.tokens, 4);
    assert_eq!(p.decode.tokens, 1);
    assert_eq!(p.prefill.operators["7"]["router.d2h"].calls, 1);
    assert_eq!(p.decode.operators["8"]["router.d2h"].bytes, 512);
}

#[test]
fn wide_expert_trace_json_round_trip() {
    let trace = RouteTrace {
        layer: 71,
        position: 4096,
        resident: 320,
        ids: vec![0, 255, 256, 511],
    };
    let stored = serde_json::to_vec(&trace).unwrap();
    let next: RouteTrace = serde_json::from_slice(&stored).unwrap();
    assert_eq!(next.ids, trace.ids);
}
