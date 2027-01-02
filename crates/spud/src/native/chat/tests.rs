use super::*;
#[test]
fn browser_precision_switches_reach_setup_and_server() -> Result<()> {
    use clap::CommandFactory;
    for (exact, q8) in [(false, false), (true, false), (false, true)] {
        let mut o = optimize::Options::browser("x".into(), 262144, false);
        o.exact_scores = exact;
        o.q8_prompt = q8;
        for action in ["plan", "serve"] {
            let cmd = o.command(action, &o.defaults())?;
            let cli = crate::Cli::command().try_get_matches_from(
                std::iter::once(std::ffi::OsStr::new("spud")).chain(cmd.get_args()),
            )?;
            let args = cli.subcommand().unwrap().1;
            assert_eq!(args.get_flag("wmma_scores"), !exact);
            assert_eq!(args.get_flag("q8_prompt"), q8);
            for switch in [
                "early_stage",
                "stage_16",
                "map_embedding",
                "gpu_prompt_groups",
                "prefetch_experts",
                "wide_experts",
            ] {
                assert!(args.get_flag(switch), "missing {switch} on {action}");
            }
            if action == "serve" {
                assert!(args.get_flag("paired_mmq") && args.get_flag("rolling_experts"));
            }
        }
    }
    Ok(())
}

#[test]
fn lookup_requires_explicit_opt_in() -> Result<()> {
    use clap::Parser;
    for (extra, lookup) in [
        (&[][..], false),
        (&["--no-mtp-ngram"], false),
        (&["--mtp-ngram"], true),
    ] {
        let crate::Command::Chat(args) =
            crate::Cli::try_parse_from(["spud", "chat"].iter().chain(extra))?.command
        else {
            unreachable!()
        };
        let o = optimize::Options::browser("x".into(), 262144, args.mtp_ngram);
        assert_eq!(
            o.environment,
            if lookup {
                "browser-v1-ngram"
            } else {
                "browser-v1"
            }
        );
        assert_eq!(o.mode(), if lookup { "mtp-2+ngram" } else { "mtp-2" });
        for action in ["plan", "bench", "serve"] {
            let cmd = o.command(action, &o.defaults())?;
            assert!(cmd.get_args().any(|a| a == "--mtp-2"));
            assert_eq!(cmd.get_args().any(|a| a == "--ngram"), lookup);
        }
    }
    assert_eq!(optimize::Options::default().mode(), "mtp-2");
    Ok(())
}

#[test]
fn ranking_ignores_noise_but_switches_for_a_clear_win() {
    rank_placements(&mut []);
    let mut rows = [
        json!({"score_s":10.1,"settings":{"ple_queue_depth":16}}),
        json!({"score_s":10.0,"settings":{"ple_queue_depth":64}}),
    ];
    rank_placements(&mut rows);
    assert_eq!(rows[0]["score_s"], 10.1);
    rows[1]["score_s"] = json!(9.0);
    rank_placements(&mut rows);
    assert_eq!(rows[0]["score_s"], 9.0);
    assert_eq!(rows[0]["settings"]["ple_queue_depth"], 64);
}

#[test]
fn quick_setup_keeps_the_smaller_tile_as_a_fallback() {
    let passed = [json!({"tile":4096})];
    assert!(skip_fallback(false, &passed));
    assert!(!skip_fallback(true, &passed));
    assert!(!skip_fallback(false, &[]));
    assert!(skip_fallback(false, &[json!({"tile":2048})]));
}

#[test]
fn contexts_and_bounds() {
    assert_eq!(context("1m"), Ok(1048576));
    assert_eq!(context("262144"), Ok(262144));
    assert_eq!(context("128K"), Ok(131072));
    let range = |low, high| optimize::ExpertRange {
        low,
        high,
        count: 10240,
    };
    let small = optimize::ExpertRange {
        low: 0,
        high: 15,
        count: 15,
    };
    assert_eq!(counts(small, 100, 50, 2, false), [10, 9, 15]);
    assert_eq!(
        counts(range(0, 4000), 16000, 7200, 2, false),
        [2000, 1840, 2160]
    );
    assert_eq!(
        counts(range(0, 7000), 24000, 7200, 2, false),
        [4800, 4560, 5040]
    );
    assert_eq!(
        counts(range(0, 7000), 16000, 7200, 1, true),
        [4000, 3680, 4320, 3360, 4640, 6680]
    );
    assert_eq!(
        counts(range(0, 10240), 32000, 7200, 2, false),
        [7600, 7280, 10240]
    );
    for low in [0, 2200, 6000] {
        for width in 0..=500 {
            let mut trials = counts(range(low, low + width), 16000, 7200, 2, false);
            assert!(trials.iter().all(|n| (low..=low + width).contains(n)));
            trials.sort_unstable();
            trials.dedup();
            assert_eq!(trials.len() as u64, (width + 1).min(3));
        }
    }
}

#[test]
fn gguf_chat_uses_auto_and_forwards_overrides() -> Result<()> {
    use clap::{CommandFactory, Parser};
    let parse = |argv: &[&str]| -> Result<Options> {
        let crate::Command::Chat(args) = crate::Cli::try_parse_from(argv)?.command else {
            unreachable!()
        };
        Ok(args)
    };
    let options = parse(&["spud", "chat", "model.gguf"])?;
    let model = options.model.as_deref().unwrap();
    let cmd = gguf::command("serve", &options, model, None, None)?;
    assert_eq!(
        cmd.get_args().collect::<Vec<_>>(),
        ["serve", "--model", "model.gguf", "--tune-on-start"]
    );

    let args = parse(&[
        "spud",
        "chat",
        "model.gguf",
        "--ple",
        "engram.spudple",
        "--ctx",
        "64K",
        "--mtp-ngram",
        "--exact-scores",
        "--q8-prompt",
        "--dynamic-experts",
    ])?;
    for action in ["serve", "optimize"] {
        let cmd = gguf::command(action, &args, model, args.ple.as_deref(), args.ctx)?;
        let cli = crate::Cli::command().try_get_matches_from(
            std::iter::once(std::ffi::OsStr::new("spud")).chain(cmd.get_args()),
        )?;
        let matches = cli.subcommand().unwrap().1;
        assert_eq!(matches.get_one::<PathBuf>("model"), options.model.as_ref());
        assert_eq!(matches.get_one::<PathBuf>("ple"), args.ple.as_ref());
        assert_eq!(matches.get_one::<u64>("ctx"), Some(&65536));
        assert!(matches.get_flag("exact_scores") && matches.get_flag("q8_prompt"));
        if action == "serve" {
            assert!(
                matches.get_flag("ngram")
                    && matches.get_flag("dynamic_experts")
                    && matches.get_flag("tune_on_start")
            );
        } else {
            assert!(matches.get_flag("mtp_ngram") && matches.get_flag("suite"));
        }
    }
    Ok(())
}

#[test]
fn recall_gguf_companion_only_for_last_model() -> Result<()> {
    use clap::Parser;
    let crate::Command::Chat(mut args) = crate::Cli::try_parse_from(["spud", "chat"])?.command
    else {
        unreachable!()
    };
    let model = Path::new("qwen.gguf");
    let file = env::temp_dir().join(format!("spud-browser-{}.spudple", std::process::id()));
    let saved = json!({"model":model,"ple":file});
    File::create_new(&file)?;
    let previous = gguf::companion(&args, model, &saved);
    fs::remove_file(&file)?;
    assert_eq!(previous?, Some(file));
    assert!(gguf::companion(&args, model, &saved).is_err());
    assert_eq!(
        gguf::companion(&args, Path::new("muse.gguf"), &saved)?,
        None
    );
    args.model = Some(model.into());
    assert_eq!(gguf::companion(&args, model, &saved)?, None);
    Ok(())
}

#[test]
fn choose_gguf_without_forcing_ple_and_keep_v2_pair_checks() -> Result<()> {
    let dir = env::temp_dir().join(format!("spud-picker-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let main = dir.join("model.GGUF");
    let pack = dir.join("pack.spud");
    let pages = pack.with_extension("spudple");
    File::create_new(&main)?;
    File::create_new(&pack)?;
    assert!(picker::direct(&main, None)?);
    assert!(picker::direct(&pack, None).is_err());
    File::create_new(&pages)?;
    assert!(picker::direct(&main, Some(&pages))?);
    assert!(!picker::direct(&pack, None)?);
    assert!(picker::direct(&pack, Some(&pages)).is_err());
    assert!(picker::direct(&pages, None).is_err());

    use clap::Parser;
    let crate::Command::Chat(args) = crate::Cli::try_parse_from(["spud", "chat"])?.command else {
        unreachable!()
    };
    for quant in ["UD-IQ4_XS", "UD-Q4_K_XL"] {
        let gguf = dir.join(format!("Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"));
        let table = dir.join(format!("{quant}-Q8.spudple"));
        File::create_new(&gguf)?;
        File::create_new(&table)?;
        assert_eq!(gguf::companion(&args, &gguf, &Value::Null)?, Some(table));
        File::create_new(gguf.with_extension("spudple"))?;
        assert_eq!(gguf::companion(&args, &gguf, &Value::Null)?, None);
    }
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(feature = "dflash-eval")]
#[test]
fn draft_is_forwarded_to_tuning_and_serving() -> Result<()> {
    use clap::Parser;
    let argv = [
        "spud",
        "chat",
        "my model.gguf",
        "--dflash2",
        "my draft.gguf",
    ];
    let crate::Command::Chat(args) = crate::Cli::try_parse_from(argv)?.command else {
        unreachable!()
    };
    for action in ["serve", "optimize"] {
        let cmd = gguf::command(
            action,
            &args,
            args.model.as_deref().unwrap(),
            None,
            Some(65536),
        )?;
        let options: Vec<_> = cmd.get_args().collect();
        assert!(
            options
                .windows(2)
                .any(|w| w == ["--dflash2", "my draft.gguf"])
        );
        assert!(!options.iter().any(|a| *a == "--mtp" || *a == "--ngram"));
        crate::Cli::try_parse_from(std::iter::once(cmd.get_program()).chain(options))?;
    }
    for flag in ["--mtp-ngram", "--no-mtp-ngram"] {
        assert!(crate::Cli::try_parse_from(argv.into_iter().chain([flag])).is_err());
    }
    Ok(())
}
