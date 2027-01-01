use super::*;

#[test]
fn unlocked_trials_stop_at_the_serve_reserve() -> Result<()> {
    let gib = 1024 * MIB;
    let live = |host_available| Budgets {
        readings: json!({"dxgi_budget":16 * gib, "dxgi_used":0, "dxgi_margin":2 * gib}),
        gpu_cap: 15 * gib,
        gpu_available: 14 * gib,
        host_headroom: 2 * gib,
        host_available,
    };
    let weights = Weights {
        experts: (COUNT * balance::TRIPLE) as u64,
        prefix: (0..=COUNT).map(|n| (n * balance::TRIPLE) as u64).collect(),
        largest_triple: balance::TRIPLE as u64,
        ..Default::default()
    };
    let place = |budget: &Budgets| {
        Planner {
            kernels: Kernels::default(),
            cpu_activations: CpuActivations::Q8K,
            weights: &weights,
            budget,
            chunk: 512,
            threads: 1,
            fixed: None,
        }
        .place(4096)
    };
    // The maximum GPU prefix just fits the host.
    let needed = place(&live(u64::MAX)).host_required + balance::host_overhead(true);
    let mut normal = live(needed);
    prepare_budget(&mut normal, false, None)?;
    assert!(place(&normal).fits());
    let mut short = live(needed - 1);
    prepare_budget(&mut short, false, None)?;
    assert_eq!(place(&short).host_deficit, 1);
    check_baseline(&place(&normal), false)?;
    let err = check_baseline(&place(&short), false).unwrap_err();
    assert!(err.is::<CapacityExceeded>());

    // Trials give up the 640 MiB startup reserve and nothing more. The old
    // panel took another 2 GiB here.
    let mut trial = live(needed);
    prepare_budget(&mut trial, true, None)?;
    assert_eq!(trial.gpu_available, 14 * gib - 640 * MIB);
    assert_eq!(
        GpuPressure::default().initial_release(16 * gib, 0, place(&trial).gpu_required),
        0
    );
    assert!(!place(&trial).fits());
    let err = check_baseline(&place(&trial), true).unwrap_err();
    assert!(!err.is::<CapacityExceeded>());
    let mut locked = live(needed);
    prepare_budget(&mut locked, true, Some(0))?;
    assert_eq!(locked.gpu_available, normal.gpu_available);
    Ok(())
}

#[test]
fn the_loan_is_only_tried_where_a_prompt_can_use_it() {
    use clap::Parser;
    for (mode, extra, expected) in [
        ("mtp-2", &[][..], true),
        ("mtp-2+ngram", &[], true),
        ("off", &[], true),
        ("dflash2", &[], false),
        ("mtp-2", &["--prefill-chunk", "8192"], false),
        ("mtp-2", &["--kv-k", "nvfp4", "--kv-v", "nvfp4"], false),
        // Six banks of a small cache cannot hold a wider tile's workspace.
        ("mtp-2", &["--ctx", "65536"], false),
    ] {
        let args = ["spud", "plan", "--model", "x", "--prefill-chunk", "4096"];
        let args = &args[..if extra.contains(&"--prefill-chunk") {
            4
        } else {
            6
        }];
        let crate::Command::Plan(o) = crate::Cli::try_parse_from(args.iter().chain(extra))
            .unwrap()
            .command
        else {
            unreachable!()
        };
        let rows = o.limits.prefill_chunk as usize + 129;
        assert_eq!(lends(mode, &o.limits, rows), expected, "{mode} {extra:?}");
    }
}

#[test]
fn the_loan_is_only_compared_if_the_request_can_borrow() {
    use clap::Parser;
    let limits = |ctx: &str, tile: &str| {
        let args = [
            "spud",
            "plan",
            "--model",
            "x",
            "--ctx",
            ctx,
            "--prefill-chunk",
            tile,
        ];
        let crate::Command::Plan(o) = crate::Cli::try_parse_from(args).unwrap().command else {
            unreachable!()
        };
        o.limits
    };
    for (ctx, tile, short, request) in [
        ("262144", "4096", true, true),
        // The tuning request covers more of the cache than the shortest prompt.
        ("92160", "4096", true, false),
        ("8192", "4096", false, false),
        // The workspace of the whole tile is larger than the scratch of 128 rows.
        ("128", "8192", false, false),
    ] {
        let l = limits(ctx, tile);
        let shortest = l.prefill_chunk as usize + 129;
        let got = [shortest, request_rows(l.ctx)].map(|rows| lends("mtp-2", &l, rows));
        assert_eq!(got, [short, request], "{ctx} {tile}");
    }
}

#[test]
fn storage_guides_the_unlocked_panel() {
    assert_eq!(
        storage_depths(Some(&json!({"bus":"NVMe","command_queueing":true}))),
        [64, 32, 16]
    );
    assert_eq!(
        storage_depths(Some(&json!({"bus":"SATA","command_queueing":false}))),
        [1]
    );
    assert_eq!(storage_depths(Some(&json!({"bus":"USB"}))), [4, 2, 1]);
    assert_eq!(
        storage_depths(Some(
            &json!({"bus":"Storage Spaces","command_queueing":false})
        )),
        [64, 16, 4]
    );
    assert_eq!(storage_depths(None), [8, 4, 1]);
}

// A trial of a narrower tile must borrow what a fresh worker would.
#[test]
fn smaller_mtp_trial_matches_fresh_prompt_width() -> Result<()> {
    use crate::plan::workspace::{Workspace, prompt_layout};

    let ctx = 245_760_u64;
    let mut k = automatic::streamed(KvValue::Q8, false, Kernels::default());
    k.prefill_loan = true;

    let fresh = |tile: usize| -> Result<usize> {
        let mut r = Reserve::new(ctx, tile as u64, 4);
        r.mtp_weights = 512 * MIB;
        r.expert_staging = (2 * stage_bytes(tile, balance::TRIPLE, k.stage_triples())) as u64;
        r.gpu_scratch += COUNT as u64 + r.expert_staging;
        Ok(Workspace::partition(&r, k)?.working.bytes)
    };

    let width = |bytes: usize, allocated: usize| {
        prompt_layout(
            ctx as usize * 1088,
            12_271 * 1088,
            bytes,
            1024,
            allocated * EXCHANGE_FLOATS as usize / 2048,
        )
        .unwrap()
        .tile
    };

    // The scratch selection used by Bench::apply.
    let trial = super::workspace(ctx, 1024, true).0.min(fresh(2048)?);
    let served = fresh(1024)?;

    assert_eq!(width(served, 1024), 3712);
    assert_eq!(width(trial, 2048), width(served, 1024));
    Ok(())
}

// With 1,024 rows allocated, a loan reaches 3,712 rows for a base of 512. A
// fresh 512-row worker reaches 3,840, and has two more decode slots without a
// loan.
#[test]
fn a_trial_with_less_room_than_its_worker_is_not_offered() {
    use clap::Parser;
    for (ctx, tile, loan, expected) in [
        ("131072", "1024", true, false),
        ("131072", "1024", false, false),
        ("1024", "1024", false, false),
        ("65536", "2048", true, true),
        ("262144", "4096", true, true),
    ] {
        let mut args = vec!["spud", "plan", "--model", "x", "--ctx", ctx];
        args.extend(["--prefill-chunk", tile]);
        let crate::Command::Plan(mut o) = crate::Cli::try_parse_from(args).unwrap().command else {
            unreachable!()
        };
        o.limits.kernels.prefill_loan = loan;
        let next = o.limits.prefill_chunk / 2;
        for mode in ["mtp-2", "off"] {
            let got = comparable(mode, &o.limits, next);
            assert_eq!(got, expected, "{mode} {ctx} {tile} {loan}");
        }
    }
}
