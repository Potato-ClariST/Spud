use super::cases::*;
use super::*;

fn base() -> Settings {
    Settings {
        ctx: 262144,
        threads: 8,
        prefill_chunk: 4096,
        gpu_experts: 3300,
        ple_queue_depth: 64,
        kv_v: plan::KvValue::Q8,
        gpu_mib: None,
        host_headroom_mib: 2048,
        prefetch_experts: true,
        map_embedding: true,
        prefill_loan: true,
        serving: plan::automatic::serving("mtp-2"),
    }
}

fn trial(key: &str, value: u64, prefill: f64, decode: f64) -> Trial {
    let mut s = base();
    s.set(key, value);
    let mut t = Trial::new(s);
    // One disturbed round must not decide the comparison.
    for scale in [1., 1., 0.4] {
        t.samples
            .push(json!({"prefill_tps":prefill * scale,"decode_tps":decode * scale}));
    }
    t
}

#[test]
fn one_change_per_case_and_no_pinned_options() {
    let panel = json!({"threads":[8,6,4],"ple_queue_depth":[64,32],"prefill_loan":[1,0]});
    let list = cases(base(), &panel);
    assert_eq!(list.len(), 5);
    assert_eq!(list[0], base());
    for s in &list[1..] {
        assert_eq!(AXES.iter().filter(|k| s.get(k) != base().get(k)).count(), 1);
        assert_eq!((s.prefill_chunk, s.gpu_experts), (4096, 3300));
    }
}

#[test]
fn wide_tile_beats_slightly_faster_decode() {
    let rows = [
        trial("threads", 8, 4258., 131.),
        trial("prefill_chunk", 2048, 3438., 133.),
    ];
    assert_eq!(combine(&rows).unwrap(), base());
    assert_eq!(winner(&rows, base()), Some(0));
}

#[test]
fn ties_keep_vram_room_and_defaults() {
    let rows = [
        trial("threads", 8, 4500., 150.),
        trial("gpu_experts", 3180, 4495., 149.),
        trial("gpu_experts", 3060, 4300., 140.),
        trial("threads", 6, 4520., 151.),
        trial("ple_queue_depth", 32, 5000., 151.),
    ];
    let s = combine(&rows).unwrap();
    assert_eq!((s.gpu_experts, s.threads, s.ple_queue_depth), (3180, 8, 32));
    // Not measured together yet, so the fastest single change wins.
    assert_eq!(winner(&rows, s), Some(4));
}

#[test]
fn the_prompt_loan_only_goes_when_it_loses() {
    let loan = |prefill| {
        let rows = [
            trial("threads", 8, prefill, 113.),
            trial("prefill_loan", 0, 3457., 113.),
        ];
        combine(&rows).unwrap().prefill_loan
    };
    assert!(loan(4100.));
    // Longer prompts than the trial gain more, so a tie keeps it.
    assert!(loan(3457.));
    assert!(!loan(3000.));
}

#[test]
fn a_report_holds_every_profile_setting() {
    let s = serde_json::to_value(base()).unwrap();
    assert_eq!(s.as_object().unwrap().len(), 15);
    for key in [
        "prefill_loan",
        "window_cache",
        "replay_delta",
        "gpu_sampling",
        "decode_promote",
    ] {
        assert_eq!(s[key], true, "{key}");
    }
}

#[test]
fn noise_does_not_select_the_smallest_margin() {
    // Measured on UD-IQ4_XS. The combined case, 3,060 experts, misses the
    // tie by a hair and four threads lead by 0.3%.
    let rows = [
        trial("gpu_experts", 3300, 4099., 132.5),
        trial("gpu_experts", 3180, 4083., 131.2),
        trial("gpu_experts", 3060, 4077., 129.4),
        trial("threads", 4, 4109., 133.),
    ];
    let combined = combine(&rows).unwrap();
    assert_eq!(combined.gpu_experts, 3060);
    assert_eq!(winner(&rows, combined), Some(1));
}

#[test]
fn rejected_and_pruned_cases_cannot_win() {
    let mut rows = vec![
        trial("threads", 8, 4000., 140.),
        trial("threads", 6, 3000., 100.),
        trial("threads", 4, 9000., 900.),
    ];
    rows[2].rejected = Some("margin".into());
    prune(&mut rows);
    assert!(!rows[0].pruned && rows[1].pruned);
    assert_eq!(winner(&rows, base()), Some(0));
    rows[0].rejected = Some("spill".into());
    // The slow case only counts again once it is brought back to finish its
    // rounds, which still beats having no profile.
    assert_eq!(winner(&rows, base()), None);
    assert!(combine(&rows).is_none());
    assert_eq!(revive(&mut rows), [1]);
    assert_eq!(winner(&rows, base()), Some(1));
    assert!(revive(&mut rows).is_empty());
    assert_eq!(combine(&rows).unwrap().threads, 6);
    rows[1].rejected = Some("spill".into());
    assert!(revive(&mut rows).is_empty());
    assert_eq!(winner(&rows, base()), None);
    assert!(combine(&rows).is_none());
}

#[test]
fn one_big_win_keeps_the_other_comparisons() {
    // 2K rows beat the base by far more than the pruning limit. The other
    // cases still carry the slow tile and must only compete with the base.
    let mut rows = vec![
        trial("threads", 8, 2000., 130.),
        trial("prefill_chunk", 2048, 4000., 130.),
        trial("gpu_experts", 3180, 1990., 129.),
        trial("threads", 6, 2000., 142.),
        trial("ple_queue_depth", 16, 1000., 130.),
    ];
    prune(&mut rows);
    let pruned: Vec<_> = rows.iter().map(|t| t.pruned).collect();
    assert_eq!(pruned, [false, false, false, false, true]);
    let s = combine(&rows).unwrap();
    assert_eq!(
        (s.prefill_chunk, s.gpu_experts, s.threads, s.ple_queue_depth),
        (2048, 3180, 6, 64)
    );
    assert_eq!(winner(&rows, s), Some(1));
    // Options fall back to the best case when the base itself fails.
    rows[0].rejected = Some("margin".into());
    rows[2].rejected = Some("margin".into());
    let s = combine(&rows).unwrap();
    assert_eq!((s.prefill_chunk, s.gpu_experts, s.threads), (2048, 3300, 6));
}

#[test]
fn drift_during_the_rematch_cancels_out() {
    let mut rows = vec![
        trial("threads", 8, 4000., 130.),
        trial("ple_queue_depth", 16, 4200., 135.),
    ];
    let mut s = base();
    s.set("ple_queue_depth", 16);
    s.set("threads", 6);
    // Everything runs 10% slower later on. The combined case gains 3%.
    let mut last = Trial::new(s);
    last.samples = vec![json!({"prefill_tps":4200. * 0.927,"decode_tps":135. * 0.927})];
    rows.push(last);
    assert_eq!(winner(&rows, s), Some(1));
    let early = rows[1].score();
    let late = vec![json!({"prefill_tps":4200. * 0.9,"decode_tps":135. * 0.9})];
    correct_drift(&mut rows, 1, late);
    assert_eq!(rows[1].score(), early);
    assert!((rows[2].score().unwrap() - early.unwrap() / 1.03).abs() < 1e-6);
    assert_eq!(winner(&rows, s), Some(2));
}

#[test]
fn a_layout_that_spills_on_its_own_load_yields_to_the_next_case() {
    // Measured on UD-IQ3_XXS at 64K. 5,192 experts only spill after a
    // fresh load. The larger count stays resident.
    let mut rows = [
        trial("gpu_experts", 5312, 4074., 135.3),
        trial("gpu_experts", 5192, 4077., 133.4),
    ];
    let combined = combine(&rows).unwrap();
    assert_eq!(winner(&rows, combined), Some(1));
    rows[1].rejected = Some("992 MiB of VRAM reads at 26 GB/s".into());
    assert_eq!(winner(&rows, combined), Some(0));
}

#[test]
fn a_spilled_pinned_count_needs_a_fresh_load() {
    let mut loaded = trials::Loaded {
        experts: 3300,
        tile: 4096,
        loan: true,
        mirrored: false,
        healthy: true,
        reference: 450.,
    };
    let mut narrow = base();
    narrow.set("prefill_chunk", 2048);
    let mut bare = base();
    bare.set("prefill_loan", 0);
    assert!(loaded.proves(base()) && !loaded.proves(narrow) && !loaded.proves(bare));
    // Its timed trials can still succeed, only slower.
    loaded.healthy = false;
    assert!(!loaded.proves(base()) && !loaded.proves(narrow));
    loaded.healthy = true;
    loaded.mirrored = true;
    assert!(!loaded.proves(base()));
}
