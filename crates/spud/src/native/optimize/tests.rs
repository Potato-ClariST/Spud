use super::*;
use sweep::*;
/// Counts above `edge` spill. Record every probe.
fn search(low: u64, high: u64, edge: u64) -> (Option<u64>, Vec<u64>) {
    let mut seen = vec![];
    let found = cliff(low, high, 50, |n| {
        seen.push(n);
        Ok((n > edge).then_some(0))
    })
    .unwrap();
    (found, seen)
}

#[test]
fn spilled_coarse_points_never_win() {
    // The old sweep compared draft latency between its four coarse points.
    // With all of them spilled it accepted the least bad one.
    let (found, seen) = search(200, 4000, 900);
    let found = found.unwrap();
    assert!((850..=900).contains(&found), "{found}");
    assert!(seen.iter().filter(|&&n| n > 900).count() >= 4);
    assert_eq!(search(200, 4000, 199).0, None);
    assert_eq!(search(200, 4000, 200).0, Some(200));
}

#[test]
fn cliff_far_below_the_top_is_found() {
    // Below top - 16 * step, where the old search never looked.
    for edge in [3999, 3800, 2390, 1500, 1001, 1000] {
        let (found, seen) = search(1000, 4000, edge);
        let found = found.unwrap();
        assert!(found <= edge && edge - found < 50, "{edge}: {found}");
        assert!(seen.len() <= 14, "{edge}: {} loads", seen.len());
        assert!(seen.iter().all(|n| (1000..=4000).contains(n)));
    }
}

#[test]
fn displaced_bytes_shorten_the_search() {
    // Measured on UD-IQ4_XS: 3,400 experts displaced 96 experts of memory.
    let mut seen = vec![];
    let found = cliff(500, 3400, 50, |n| {
        seen.push(n);
        Ok((n > 3310).then(|| n - 3304))
    });
    assert_eq!(found.unwrap(), Some(3304));
    assert_eq!(seen, [3400, 3304, 3352]);
}

#[test]
fn prefill_gain_outweighs_decode_noise() {
    // Rust 70K rates: 4K rows cost 1% of decode here and save 24% of prefill.
    let wide = request_seconds(4258., 131.);
    let narrow = request_seconds(3438., 132.4);
    assert!(wide * TIE < narrow);
    // A real decode collapse still loses.
    assert!(request_seconds(4315., 113.4) > request_seconds(4592., 153.1) * TIE);
}

#[test]
fn healthy_top_needs_one_probe_and_errors_stop() {
    assert_eq!(search(1000, 4000, 4000), (Some(4000), vec![4000]));
    assert_eq!(search(7, 7, 7), (Some(7), vec![7]));
    assert_eq!(search(7, 7, 6), (None, vec![7]));
    assert!(cliff(0, 10, 1, |_| bail!("device lost")).is_err());
    assert!(cliff(11, 10, 1, |_| Ok(None)).is_err());
}

#[test]
fn alternative_expert_geometry() {
    // Three different layer prices, five experts per layer, partial last cycle.
    let mut r = json!({"weights":{"expert_count":15,"experts":300,"expert_cycle_bytes":[10,20,30]},
            "placement":{"gpu_experts":8,"cpu_experts":7,"gpu_expert_bytes":150,
            "reserve":{"recurrence":0,"convolution":0},"host_required":0},
            "budget":{"host_available":131*MIB+5120+65536+30}});
    assert_eq!(
        bounds(&r).unwrap(),
        ExpertRange {
            low: 6,
            high: 8,
            count: 15
        }
    );
    for bad in [
        json!([]),
        json!([10, 30]),
        json!([0, 20, 40]),
        json!([1, 1, 1]),
    ] {
        r["weights"]["expert_cycle_bytes"] = bad;
        assert!(bounds(&r).is_err());
    }
    r["weights"] = json!({"expert_count":15,"experts":300});
    r["placement"]["gpu_expert_bytes"] = 160.into();
    assert_eq!(bounds(&r).unwrap().low, 7);
    r["placement"]["cpu_experts"] = 8.into();
    assert!(bounds(&r).is_err());
}

#[test]
fn mixed_bounds() {
    let mut cycle = vec![10; 40];
    cycle[0] = 20;
    let mut r = json!({"weights":{"expert_count":10240,"experts":410*256,"expert_cycle_bytes":cycle},
        "placement":{"gpu_experts":41,"cpu_experts":10199,"gpu_expert_bytes":430,"reserve":{"recurrence":0,"convolution":0},"host_required":0},
        "budget":{"host_available":131*MIB+5120+65536+29}});
    assert_eq!(
        bounds(&r).unwrap(),
        ExpertRange {
            low: 40,
            high: 41,
            count: 10240
        }
    );
    r["placement"]["gpu_expert_bytes"] = 431.into();
    assert!(bounds(&r).is_err());
}

fn parsed(args: &[&str]) -> Result<Options, clap::Error> {
    use clap::{Args, FromArgMatches};
    let command = Options::augment_args(clap::Command::new("optimize").no_binary_name(true));
    let matches = command.try_get_matches_from([&["--model", "m.gguf"], args].concat())?;
    Options::from_arg_matches(&matches)
}

fn arguments(o: &Options) -> Vec<String> {
    let c = o.base("bench").unwrap();
    c.get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect()
}

#[test]
fn companion_and_mode_reach_every_child() -> Result<()> {
    let o = parsed(&["--ple", "table.spudple"])?;
    assert_eq!(o.mode(), "mtp-2");
    assert_eq!(o.min_gpu_margin_mib, 512);
    let args = arguments(&o);
    assert!(args.windows(2).any(|w| w == ["--ple", "table.spudple"]));
    assert!(!args.iter().any(|a| a == "--no-mtp" || a == "--dflash2"));

    let o = parsed(&["--no-mtp"])?;
    assert_eq!(o.mode(), "off");
    assert!(arguments(&o).iter().any(|a| a == "--no-mtp"));
    let mut c = Command::new("spud");
    o.kernels(&mut c);
    o.serving(&mut c);
    assert!(!c.get_args().any(|a| a.to_string_lossy().contains("mtp")));
    Ok(())
}

/// Every generated command must also parse as the server it starts.
fn server_accepts(o: &Options) -> Result<Vec<String>> {
    use clap::CommandFactory;
    let c = o.serve_command()?;
    let args: Vec<_> = c
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    crate::Cli::command()
        .try_get_matches_from(std::iter::once("spud".to_owned()).chain(args.clone()))?;
    Ok(args)
}

#[test]
fn explicit_cache_adapts_to_packs_without_a_draft_block() -> Result<()> {
    for has_block in [true, false] {
        let mut o = parsed(&["--serve", "--kv-v", "q8"])?;
        o.adapt(|| Ok(has_block))?;
        let args = server_accepts(&o)?;
        assert_eq!(args.iter().any(|a| a == "--mtp-2"), has_block);
        assert_eq!(args.iter().any(|a| a == "--no-mtp"), !has_block);
    }
    // Saved kernels need no look at the pack.
    let mut o = parsed(&["--serve"])?;
    o.adapt(|| bail!("opened the model"))?;
    server_accepts(&o)?;
    #[cfg(feature = "dflash-eval")]
    {
        let mut o = parsed(&["--serve", "--kv-v", "q8", "--dflash2", "draft.gguf"])?;
        o.adapt(|| Ok(false))?;
        let args = server_accepts(&o)?;
        assert!(args.iter().any(|a| a == "--dflash2"));
        assert!(!args.iter().any(|a| a == "--no-mtp"));
    }
    Ok(())
}

#[cfg(feature = "dflash-eval")]
#[test]
fn dflash_replaces_the_embedded_draft() -> Result<()> {
    let o = parsed(&["--dflash2", "draft.gguf"])?;
    assert_eq!(o.mode(), "dflash2");
    let args = arguments(&o);
    assert!(args.windows(2).any(|w| w == ["--dflash2", "draft.gguf"]));
    assert!(parsed(&["--dflash2", "draft.gguf", "--no-mtp"]).is_err());
    // Manual kernels would bypass the saved placement that the draft needs.
    let serve = |kv: &str| {
        let o = parsed(&["--dflash2", "draft.gguf", "--serve", "--kv-v", kv]).unwrap();
        o.serve_command()
    };
    let c = serve("q8")?;
    let args: Vec<_> = c.get_args().map(|a| a.to_string_lossy()).collect();
    assert!(args.iter().any(|a| a == "--dflash2"));
    assert!(
        !args
            .iter()
            .any(|a| a.contains("mtp") || a.contains("kv") || a == "--packed-kv")
    );
    assert!(serve("nvfp4").is_err());
    Ok(())
}

#[test]
fn only_a_complete_matching_report_is_saved() {
    let settings = json!({"ctx":1,"threads":8,"prefill_chunk":4096,"gpu_experts":9,
        "ple_queue_depth":16,"kv_v":"q8","gpu_mib":null,"host_headroom_mib":2048,
        "prefetch_experts":false,"map_embedding":true,"prefill_loan":true,
        "window_cache":true,"replay_delta":true,"gpu_sampling":true,"decode_promote":true});
    let report = json!({"schema":2,"profile_key":"k","workload":TUNE_WORKLOAD,"speculation":"off",
        "winner":0,"results":[{"id":0,"ok":true,"settings":settings,"prefill_tps":4000.,
        "decode_tps":100.,"score_s":18.4,"min_gpu_gb_s":300.,"samples":[{},{},{}]}],
        "search":[{"gpu_experts":12,"slow_bytes":9,"rejected":"spill"},
            {"gpu_experts":9,"slow_bytes":0,"rejected":null}]});
    let pins = json!({"threads":8});
    assert!(winner(&report, &pins, "k", "off", 3).is_ok());
    assert!(winner(&report, &pins, "k", "mtp-2", 3).is_err());
    assert!(winner(&report, &pins, "other", "off", 3).is_err());
    assert!(winner(&report, &json!({"threads":4}), "k", "off", 3).is_err());
    for (path, value) in [
        ("/winner", Value::Null),
        ("/results/0/ok", json!(false)),
        ("/results/0/score_s", Value::Null),
        ("/workload", json!("balanced-high-v1")),
        // A case dropped after one round.
        ("/results/0/samples", json!([{}])),
        ("/results/0/pruned", json!(true)),
        // A pinned count that reads slowly in an otherwise good trial.
        (
            "/search/1/rejected",
            json!("994 MiB of VRAM reads at 26 GB/s"),
        ),
        ("/search/1/slow_bytes", json!(994 << 20)),
        ("/search/1/gpu_experts", json!(8)),
        ("/search", Value::Null),
    ] {
        let mut bad = report.clone();
        let (parent, name) = path.rsplit_once('/').unwrap();
        let parent = bad.pointer_mut(parent).unwrap();
        match name.parse::<usize>() {
            Ok(i) => parent[i] = value,
            Err(_) => parent[name] = value,
        }
        assert!(winner(&bad, &pins, "k", "off", 3).is_err(), "{path}");
    }
}

#[test]
fn direct_winner_requires_resident_memory_and_matching_pins() -> Result<()> {
    let mut report = json!({"schema":2,"direct":true,"profile_key":"m","workload":TUNE_WORKLOAD,
        "winner":0,"speculation":"ngram","results":[{"id":0,"ok":true,"speculation":"ngram",
        "scan":{"slow_bytes":0},"samples":[{},{},{}],"prefill_tps":1000.0,"decode_tps":60.0,
        "score_s":42.0,"min_gpu_gb_s":250.0,"settings":{"kv_v":"q8","ctx":8192,"gpu_mib":null,
        "prefill_chunk":2048,"host_headroom_mib":2048,"ngram":true}}]});
    let check =
        |r: &Value, rows| winner(r, &json!({"prefill_chunk":rows}), "m", "ngram", 3).is_ok();
    assert!(check(&report, 2048));
    assert!(!check(&report, 4096));
    report["results"][0]["scan"]["slow_bytes"] = 1.into();
    assert!(!check(&report, 2048));
    report["results"][0]["scan"]["slow_bytes"] = 0.into();
    report["results"][0]["settings"]["ngram"] = false.into();
    assert!(!check(&report, 2048));
    Ok(())
}

#[test]
fn direct_serve_does_not_add_qwen_expert_flags() -> Result<()> {
    use clap::CommandFactory;
    for extra in [&[][..], &["--ngram"], &["--no-mtp"]] {
        let mut flags = vec!["--serve", "--kv-v", "q8", "--environment", "local"];
        flags.extend_from_slice(extra);
        let o = parsed(&flags)?;
        let c = o.serve_for(true)?;
        crate::Cli::command().try_get_matches_from(
            std::iter::once(std::ffi::OsStr::new("spud")).chain(c.get_args()),
        )?;
        for flag in [
            "--mtp-2",
            "--elastic-experts",
            "--rolling-experts",
            "--kv-v",
        ] {
            assert!(!c.get_args().any(|a| a == flag));
        }
        for flag in extra {
            assert_eq!(c.get_args().filter(|a| a == flag).count(), 1);
        }
    }
    assert!(parsed(&["--ngram", "--no-mtp"]).is_err());
    Ok(())
}

#[cfg(feature = "dflash-eval")]
#[test]
fn direct_draft_options_survive_plan_bench_and_serve() -> Result<()> {
    use clap::CommandFactory;
    let flags = [
        "--dflash2",
        "nano",
        "--dflash-q8",
        "--adaptive-window",
        "--dflash-shortlist",
    ];
    let o = parsed(&flags)?;
    for action in ["plan", "bench", "serve"] {
        let mut c = o.base(action)?;
        if action == "bench" {
            c.args(["--suite", "tune"]);
        }
        crate::Cli::command().try_get_matches_from(
            std::iter::once(std::ffi::OsStr::new("spud")).chain(c.get_args()),
        )?;
        for flag in flags {
            assert!(c.get_args().any(|a| a == flag));
        }
    }
    assert!(parsed(&["--ngram", "--dflash2", "draft.gguf"]).is_err());
    Ok(())
}
