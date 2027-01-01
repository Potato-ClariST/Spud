use super::*;
use crate::{Cli, Command};
use clap::{CommandFactory, FromArgMatches};
use serde_json::{Value, json};

#[test]
fn changed_driver_or_storage_never_reuses_tuning() -> Result<()> {
    let info = json!({"gpu":{"display_driver":"32.1","hip_driver":10,"runtime":10},
        "storage":{"main":{"identity":"ssd1"},"ple":{"identity":"ssd2","firmware":"1","physical_sector":512}}});
    let key = |device: &Value| fingerprint(&subject("mtp-2", device), "1.0.0", 1);
    let original = key(&info)?;
    let mut saved = example();
    saved["profile_key"] = json!(original);
    let data = serde_json::to_vec(&saved)?;
    assert!(parse(&data, "work", "mtp-2", &key(&info)?).is_ok());
    for path in [
        "/gpu/display_driver",
        "/gpu/hip_driver",
        "/gpu/runtime",
        "/storage/main/identity",
        "/storage/ple/identity",
        "/storage/ple/firmware",
        "/storage/ple/physical_sector",
    ] {
        let mut changed = info.clone();
        *changed.pointer_mut(path).unwrap() = json!("changed");
        let new = key(&changed)?;
        assert_ne!(original, new);
        assert!(parse(&data, "work", "mtp-2", &new).is_err());
    }
    Ok(())
}

fn subject<'a>(mode: &'a str, hardware: &'a Value) -> Subject<'a> {
    Subject {
        environment: "work",
        mode,
        manifest: [1; 32],
        dflash: None,
        hardware,
    }
}

#[test]
fn rebuilds_keep_profiles_until_the_kernel_epoch_changes() -> Result<()> {
    let hw = json!({"gpu":{"display_driver":"32.1"}});
    let base = fingerprint(&subject("mtp-2", &hw), "1.0.0", 1)?;
    // No executable bytes take part, so the same source state repeats.
    assert_eq!(base, fingerprint(&subject("mtp-2", &hw), "1.0.0", 1)?);
    let mut keys = vec![base];
    keys.push(fingerprint(&subject("mtp-2", &hw), "1.0.0", 2)?);
    keys.push(fingerprint(&subject("mtp-2", &hw), "1.0.1", 1)?);
    for mode in ["mtp-2+ngram", "dflash2", "off"] {
        keys.push(fingerprint(&subject(mode, &hw), "1.0.0", 1)?);
    }
    for change in [
        |s: &mut Subject| s.manifest = [2; 32],
        |s: &mut Subject| s.environment = "home",
        |s: &mut Subject| s.dflash = Some("draft"),
    ] {
        let mut s = subject("mtp-2", &hw);
        change(&mut s);
        keys.push(fingerprint(&s, "1.0.0", 1)?);
    }
    let total = keys.len();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), total);
    Ok(())
}

#[test]
fn version_one_files_are_ignored() {
    let mut old = example();
    old["schema"] = json!(1);
    old["kind"] = json!("mtp-placement-v1");
    assert_eq!(resolve(&[], Some(old)).0.profile.status, "invalid");
    assert!(FOLDER.ends_with("v2"));
}

#[test]
fn plain_and_dflash_profiles_select_their_own_mode() -> Result<()> {
    let mut data = example();
    data["speculation"] = json!("off");
    let (l, depth) = resolve(&["--no-mtp"], Some(data.clone()));
    assert!(l.profile.measured(4900) && !depth.enabled());
    assert_eq!(depth.mode(&l), "off");
    assert_eq!(resolve(&[], Some(data.clone())).0.profile.status, "invalid");
    // A pack without the draft block needs no flag.
    assert_eq!(speculation(false, &l, depth), "off");

    data["speculation"] = json!("dflash2");
    let bytes = serde_json::to_vec(&data)?;
    assert!(parse(&bytes, "work", "dflash2", "abc").is_ok());
    assert!(parse(&bytes, "work", "mtp-2", "abc").is_err());
    #[cfg(feature = "dflash-eval")]
    {
        let flash = DraftDepth {
            dflash: Some(1),
            ..Default::default()
        };
        let (mut l, _) = resolve(&[], None);
        assert_eq!(speculation(true, &l, flash), "dflash2");
        let mut depth = flash;
        activate("dflash2", &mut l, &mut depth);
        assert_eq!(depth.mode(&l), "dflash2");
        assert!(!depth.enabled());
    }
    Ok(())
}

fn example() -> Value {
    json!({
        "schema":2, "kind":"placement-v2", "speculation":"mtp-2", "profile_key":"abc", "environment":"work",
        "settings":{"ctx":131072, "threads":8, "prefill_chunk":1024, "gpu_experts":4900,
                    "gpu_mib":13056, "host_headroom_mib":3072, "kv_v":"nvfp4",
                    "prefetch_experts":true, "map_embedding":true, "prefill_loan":true,
                    "window_cache":true, "replay_delta":true, "gpu_sampling":true,
                    "decode_promote":true}
    })
}

fn resolve(extra: &[&str], data: Option<Value>) -> (Limits, DraftDepth) {
    let args = ["spud", "plan", "--model", "x", "--environment", "work"];
    let m = Cli::command()
        .try_get_matches_from(args.iter().chain(extra))
        .unwrap();
    let Command::Plan(mut opts) = Cli::from_arg_matches(&m).unwrap().command else {
        unreachable!()
    };
    let mode = speculation(true, &opts.limits, opts.depth);
    opts.limits.profile.status = opts.profile.select(
        &mut opts.limits,
        &mut opts.depth,
        mode,
        m.subcommand().unwrap().1,
        || {
            data.map(|json| parse(&serde_json::to_vec(&json)?, "work", mode, "abc"))
                .transpose()
        },
    );
    (opts.limits, opts.depth)
}

#[test]
fn legacy_and_tuned_ple_depth() {
    let mut data = example();
    assert_eq!(resolve(&[], Some(data.clone())).0.ple_queue_depth, 16);
    data["settings"]["ple_queue_depth"] = json!(4);
    assert_eq!(resolve(&[], Some(data.clone())).0.ple_queue_depth, 4);
    assert_eq!(
        resolve(&["--ple-queue-depth", "16"], Some(data.clone()))
            .0
            .ple_queue_depth,
        16
    );
    data["settings"]["ple_queue_depth"] = json!(64);
    assert_eq!(resolve(&[], Some(data.clone())).0.ple_queue_depth, 64);
    data["settings"]["ple_queue_depth"] = json!(65);
    assert!(!resolve(&[], Some(data)).0.profile.active());
}

#[test]
fn placement_must_match_the_default_draft_mode() {
    let mut data = example();
    assert!(resolve(&[], Some(data.clone())).0.profile.active());
    data["speculation"] = json!("mtp-2+ngram");
    assert_eq!(resolve(&[], Some(data)).0.profile.status, "invalid");
}

#[test]
fn defaults_select_the_measured_placement() {
    let (l, depth) = resolve(&[], Some(example()));
    assert!(l.profile.active() && depth.two && !l.lookup());
    assert_eq!(depth.mode(&l), "mtp-2");
    assert_eq!(l.profile.experts, Some(4900));
    assert_eq!(l.gpu_experts, None);
    assert_eq!((l.ctx, l.threads, l.prefill_chunk), (131072, Some(8), 1024));
    assert_eq!((l.gpu_mib, l.host_headroom_mib), (Some(13056), 3072));
    assert!(l.kernels.rdna4 && l.kernels.device_routing && l.kernels.fused_decode);
    assert!(l.kernels.stream_experts && l.kernels.wide_experts && l.kernels.stage_16);
    assert!(l.kernels.wmma_scores);
    let (exact, _) = resolve(&["--exact-scores"], Some(example()));
    assert!(exact.profile.active() && !exact.kernels.wmma_scores);
    assert_eq!(exact.profile.experts, l.profile.experts);
    let (q8, _) = resolve(&["--q8-prompt"], Some(example()));
    assert!(q8.profile.active() && q8.kernels.q8_prompt && !l.kernels.q8_prompt);
    assert_eq!(q8.profile.experts, l.profile.experts);
    // Only a Q8 cache can lend space to a prompt.
    assert!(!l.kernels.prefill_loan);
    let mut data = example();
    data["settings"]["kv_v"] = json!("q8");
    assert!(resolve(&[], Some(data)).0.kernels.prefill_loan);
    let (legacy, _) = resolve(&["--rdna4"], Some(example()));
    assert!(legacy.profile.active() && legacy.kernels.wmma_scores);
    assert_eq!(legacy.profile.experts, l.profile.experts);
    assert!(l.kernels.packed_kv);
    assert!(l.kernels.early_stage && l.kernels.prefetch_experts && l.kernels.gpu_prompt_groups);
    assert!(l.map_embedding);
    assert_eq!(l.cpu_activations, CpuActivations::Q8K);
    assert_eq!(l.kernels.kv_v, KvValue::Nvfp4);
    assert_eq!(l.kv_k, "nvfp4");
}

#[test]
fn serving_choices_survive_the_round_trip_and_flags_win() {
    use crate::plan::automatic::Serving;
    for on in 0..5 {
        let [loan, cache, delta, sampling, promote] = std::array::from_fn(|i| i == on);
        let mut data = example();
        let s = &mut data["settings"];
        s["kv_v"] = json!("q8");
        s["prefill_loan"] = json!(loan);
        s["window_cache"] = json!(cache);
        s["replay_delta"] = json!(delta);
        s["gpu_sampling"] = json!(sampling);
        s["decode_promote"] = json!(promote);
        let (l, _) = resolve(&[], Some(data.clone()));
        assert!(l.profile.measured(4900));
        assert_eq!(l.kernels.prefill_loan, loan);
        let saved = Serving {
            window_cache: cache,
            replay_delta: delta,
            gpu_sampling: sampling,
            decode_promote: promote,
        };
        assert_eq!(l.profile.serving, saved);
        for (flag, on) in [
            ("--prefill-loan", true),
            ("--prefill-loan=true", true),
            ("--prefill-loan=false", false),
        ] {
            let (l, _) = resolve(&[flag], Some(data.clone()));
            assert!(l.profile.measured(4900) && l.kernels.device_routing);
            assert_eq!(l.kernels.prefill_loan, on);
        }
    }
    // Neither manual kernels nor --no-profile pick up a saved choice.
    for manual in ["--no-profile", "--stream-experts"] {
        let (l, _) = resolve(&[manual], Some(example()));
        assert!(!l.kernels.prefill_loan && l.profile.serving == Serving::default());
    }
}

#[test]
fn explicit_defaults_and_zero_experts_are_pinned() {
    let (l, depth) = resolve(
        &[
            "--ctx",
            "262144",
            "--threads",
            "4",
            "--prefill-chunk",
            "512",
            "--gpu-experts",
            "0",
            "--gpu-mib",
            "12000",
            "--host-headroom-mib",
            "2048",
            "--cpu-activations",
            "fp32",
        ],
        Some(example()),
    );
    assert!(l.profile.active() && depth.two);
    assert_eq!(l.profile.experts, None);
    assert_eq!(l.gpu_experts, Some(0));
    assert_eq!((l.ctx, l.threads, l.prefill_chunk), (262144, Some(4), 512));
    assert_eq!((l.gpu_mib, l.host_headroom_mib), (Some(12000), 2048));
    assert_eq!(l.cpu_activations, CpuActivations::Fp32);
}

#[test]
fn manual_execution_or_disabled_profile_keeps_rdna4_without_loading_placement() {
    let (manual, depth) = resolve(
        &["--fused-decode", "--device-routing", "--mtp-2"],
        Some(example()),
    );
    assert_eq!(depth.mode(&manual), "mtp-2");
    for extra in [
        &["--no-profile"][..],
        &["--stream-experts"],
        &["--packed-kv"],
        &["--fp32-scan"],
        &["--fused-decode"],
        &["--kv-k", "q8"],
        &["--kv-v", "q8"],
    ] {
        let (l, d) = resolve(extra, Some(example()));
        assert!(l.kernels.device_routing && l.kernels.fused_decode && l.kernels.stream_experts);
        assert!(!l.profile.active() && !d.enabled());
        assert!(l.kernels.rdna4 && l.kernels.wmma_scores);
        assert_eq!((l.ctx, l.gpu_experts, l.threads), (262144, None, None));
    }
    let (l, d) = resolve(
        &[
            "--fused-decode",
            "--device-routing",
            "--mtp-1",
            "--kv-k",
            "nvfp4",
            "--kv-v",
            "nvfp4",
        ],
        Some(example()),
    );
    assert_eq!(d.label(), "mtp-1");
    assert_eq!(l.profile.status, "manual");
}

mod gpu;

#[test]
fn invalid_settings_and_wrong_identity_are_ignored() {
    assert_eq!(resolve(&[], None).0.profile.status, "missing");
    for (key, value) in [
        ("threads", json!(0)),
        ("ctx", json!(1)),
        ("prefill_chunk", json!(9000)),
        ("gpu_experts", json!(10241)),
        ("gpu_mib", json!(u64::MAX)),
        ("host_headroom_mib", json!(-1)),
        ("kv_v", json!("q2")),
        ("trust_verified", json!(true)),
    ] {
        let mut bad = example();
        bad["settings"][key] = value;
        let (l, d) = resolve(&[], Some(bad));
        assert_eq!(l.profile.status, "invalid");
        assert!(!l.profile.active() && !d.enabled());
    }
    let data = serde_json::to_vec(&example()).unwrap();
    assert!(parse(b"{", "work", "mtp-2", "abc").is_err());
    assert!(parse(&data, "default", "mtp-2", "abc").is_err());
    assert!(parse(&data, "work", "mtp-2", "other").is_err());
    assert!(environment("../work").is_err());
}

/// Tune under a tight budget, save, and reload through the profile reader.
#[test]
fn a_tight_placement_survives_the_round_trip() -> Result<()> {
    use crate::plan::{Budgets, Planner, Weights, tune::relax};
    use spud_format::{
        Tensor,
        graph::Role,
        layout::{Encoding, Layout},
    };
    const MIB: u64 = 1 << 20;
    let tensor = |name: String, role, stored_bytes| Tensor {
        name,
        dims: vec![],
        role,
        stored_bytes,
        encoding: Encoding::Q4_K,
        layout: Layout::BlockLe,
        offset: 0,
        source: 0,
        sha256: String::new(),
    };
    let mut tensors = vec![
        tensor("main".into(), Role::Decoder, 2048 * MIB),
        tensor("token_embd.weight".into(), Role::Decoder, 350 * MIB),
    ];
    tensors.extend((0..40).map(|i| tensor(format!("blk.{i}.w"), Role::Expert, 16 * MIB)));
    let place = |l: &Limits, budget: &Budgets, fixed| -> Result<_> {
        let mut weights = Weights::from_tensors(&tensors)?;
        weights.price_embedding(&tensors, l.map_embedding)?;
        Ok(Planner {
            kernels: l.kernels,
            cpu_activations: l.cpu_activations,
            weights: &weights,
            budget,
            chunk: l.prefill_chunk,
            threads: 8,
            fixed,
        }
        .place(l.ctx))
    };
    let start = || {
        let (mut l, _) = resolve(&["--ctx", "65536"], None);
        l.kernels = crate::plan::automatic::streamed(KvValue::Q8, false, l.kernels);
        l.kernels.prefill_loan = true;
        l.map_embedding = true;
        l.prefill_chunk = 128;
        l
    };
    let roomy = || Budgets {
        readings: json!({}),
        gpu_cap: u64::MAX,
        gpu_available: 64 << 30,
        host_headroom: 2 << 30,
        host_available: 64 << 30,
    };
    let full = place(&start(), &roomy(), Some(0))?;
    let mut short_gpu = roomy();
    short_gpu.gpu_available = full.gpu_required - 1;
    let mut short_host = roomy();
    // Dropping prefetch frees some RAM too. Leave one byte less than that.
    let mut serial = start();
    serial.kernels.prefill_loan = false;
    serial.kernels.prefetch_experts = false;
    short_host.host_available = place(&serial, &roomy(), None)?.host_required - 1;
    let mut short_loan = roomy();
    short_loan.host_available = place(&start(), &roomy(), None)?.host_required - 1;
    for (budget, expected) in [
        (roomy(), (true, true, true)),
        (short_loan, (false, true, true)),
        (short_gpu, (true, false, true)),
        (short_host, (false, false, false)),
    ] {
        let mut l = start();
        let mut weights = Weights::from_tensors(&tensors)?;
        weights.price_embedding(&tensors, true)?;
        relax(&mut l, &mut weights, &tensors, &budget, 8, |_| false)?;
        let k = l.kernels;
        assert_eq!(
            (k.prefill_loan, k.prefetch_experts, l.map_embedding),
            expected
        );
        let tuned = place(&l, &budget, None)?;
        assert!(tuned.fits());
        let mut data = example();
        data["settings"] = json!({"ctx":l.ctx,"threads":8,"prefill_chunk":l.prefill_chunk,
            "gpu_experts":tuned.gpu_experts,"ple_queue_depth":16,"kv_v":"q8","gpu_mib":null,
            "host_headroom_mib":2048,"prefetch_experts":l.kernels.prefetch_experts,
            "map_embedding":l.map_embedding,"prefill_loan":l.kernels.prefill_loan,
            "window_cache":true,"replay_delta":true,"gpu_sampling":true,"decode_promote":true});
        let (saved, _) = resolve(&[], Some(data));
        assert!(saved.profile.measured(tuned.gpu_experts));
        let again = place(&saved, &budget, Some(tuned.gpu_experts))?;
        assert!(again.fits());
        assert_eq!(again.gpu_required, tuned.gpu_required);
        assert_eq!(again.host_required, tuned.host_required);
        assert_eq!(again.reserve.prefill_tile, tuned.reserve.prefill_tile);
    }
    Ok(())
}

#[test]
fn profiles_without_the_fallback_choices_are_tuned_again() {
    let bare = Cli::command()
        .try_get_matches_from(["spud", "serve", "--model", "x"])
        .unwrap();
    let bare = bare.subcommand().unwrap().1;
    for missing in [
        &["prefetch_experts"][..],
        &["map_embedding"],
        &["prefetch_experts", "map_embedding"],
        &["prefill_loan"],
        &["window_cache"],
        &["replay_delta"],
        &["gpu_sampling"],
        &["decode_promote"],
    ] {
        // The key still matches. Only the settings are incomplete.
        let mut old = example();
        for name in missing {
            old["settings"].as_object_mut().unwrap().remove(*name);
        }
        let (l, _) = resolve(&[], Some(old));
        assert_eq!(l.profile.status, "invalid");
        assert!(!l.profile.active() && !l.profile.measured(4900));
        assert!(startup::eligible(l.profile.status, bare));
    }
    let mut off = example();
    off["settings"]["prefetch_experts"] = json!(false);
    off["settings"]["map_embedding"] = json!(false);
    let (l, _) = resolve(&[], Some(off));
    assert!(l.profile.measured(4900));
    assert!(!l.kernels.prefetch_experts && !l.map_embedding);
}

// Six banks of the smaller context cannot hold the workspace of a wider tile.
#[test]
fn saved_loan_respects_a_smaller_context_override() {
    let mut data = example();
    let s = &mut data["settings"];
    s["ctx"] = json!(131072);
    s["kv_v"] = json!("q8");
    s["prefill_chunk"] = json!(4096);
    s["gpu_experts"] = json!(2500);
    s["prefill_loan"] = json!(true);

    let (original, depth) = resolve(&[], Some(data.clone()));
    assert!(crate::plan::tune::default_loan(
        depth.mode(&original),
        &original
    ));

    let (l, depth) = resolve(&["--ctx", "65536"], Some(data));
    assert!(l.profile.measured(2500));
    assert!(l.profile.automatic_loan);
    assert!(!crate::plan::tune::default_loan(depth.mode(&l), &l));
    assert!(
        !l.kernels.prefill_loan,
        "unusable saved loan remains enabled"
    );
}
