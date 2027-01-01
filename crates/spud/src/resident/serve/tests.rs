use super::*;
use crate::{Cli, Command};
use clap::{CommandFactory, FromArgMatches};

#[cfg(feature = "matrix-trial")]
mod matrix;

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn device_sample_stochastic_turns_match_host() -> Result<()> {
    for extra in [
        &["--gpu-prompt-groups", "--mtp-2"][..],
        &["--gpu-prompt-groups"][..],
    ] {
        let mut worker = elastic_worker(extra)?;
        for (k, temp, freq, presence) in [
            (1, 0., 0.25, -0.5),
            (20, 0.7, 0., 0.),
            (37, 0.9, -0.15, 0.2),
            (1024, 1., 0.5, 0.1),
        ] {
            let task = serde_json::json!({
                "model":"spud","max_tokens":24,"reasoning_effort":"off",
                "messages":[{"role":"user","content":"Count from 1 to 50 with a comma between each number."}],
                "temperature":temp,"top_k":k,"top_p":0.9,"min_p":0.01,
                "frequency_penalty":freq,"presence_penalty":presence,"seed":42
            });
            worker.gpu_sampling = true;
            worker.rt.sampled_rows = None;
            let expected_gpu = temp > 0.
                && k != 1
                && k <= sample::GPU_SAMPLING_MAX_TOP_K
                && freq == 0.
                && presence == 0.;
            let (actual, device) = bench::turn(&mut worker, &task)?;
            ensure!(device["gpu_sampling"] == expected_gpu);
            if expected_gpu {
                ensure!(worker.rt.sampled_rows.is_none());
            }
            worker.gpu_sampling = false;
            let (expected, host) = bench::turn(&mut worker, &task)?;
            ensure!(device["greedy"] == false && device["speculation"] == host["speculation"]);
            ensure!(
                actual["choices"] == expected["choices"]
                    && device["generated"] == host["generated"]
            );
            if worker.draft.is_some() {
                ensure!(device["mtp"]["proposed"].as_u64().unwrap_or(0) > 0);
                ensure!(device["mtp"]["accepted"] == host["mtp"]["accepted"]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn cold_prompt_loan_recovers_after_cancel_and_expands_banks() -> Result<()> {
    use crate::resident::Span;
    use anyhow::Context;
    let mut worker = elastic_worker(&[
        "--mtp-2",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--gpu-prompt-groups",
        "--prefill-loan",
    ])?;
    let rt = &mut worker.rt;
    let state = |rt: &Runtime| {
        let view = |s: Span| (u64::from(s), s.size());
        (
            rt.tile,
            rt.gpu.quant.map(view),
            rt.cache.kv.iter().copied().map(view).collect::<Vec<_>>(),
        )
    };
    let original = state(rt);
    assert!(rt.begin_prompt_loan(rt.cache.ctx)?.is_none());
    // One token is left for the prediction, so this prompt has a 127-row tail.
    assert!(rt.begin_prompt_loan(rt.tile + 128)?.is_none());
    let rows = 4096;
    let saved = rt.begin_prompt_loan(rows + 1)?.context("no loan")?;
    assert!(rt.tile > original.0);
    let mut cursor = Cursor::START;
    let ids = vec![109; rt.tile];
    let result = rt.chunk(
        &worker.pack,
        &mut cursor,
        &ids,
        false,
        Some(&mut |_, _| anyhow::bail!("cancel after layer")),
        || Ok(()),
    );
    rt.end_prompt_loan(saved, None)?;
    rt.drain_inflight()?;
    assert_eq!(result.unwrap_err().to_string(), "cancel after layer");
    assert_eq!(cursor.pos, 0);
    assert_eq!(original, state(rt));
    rt.cache.mutable().clear()?;
    let saved = rt
        .begin_prompt_loan(rows + 1)?
        .context("loan lost after cancel")?;
    let bytes = rows * rt.cache.values.row_bytes();
    for (i, bank) in rt
        .cache
        .kv
        .iter()
        .enumerate()
        .take(plan::workspace::PROMPT_BANKS)
    {
        bank.upload(&vec![i as u8 + 1; bytes])?;
    }
    rt.end_prompt_loan(saved, Some(rows))?;
    assert_eq!(original, state(rt));
    let mut data = vec![0u8; bytes];
    for i in 0..plan::workspace::PROMPT_BANKS {
        rt.cache.kv[i].read(&mut data)?;
        assert!(data.iter().all(|&v| v == i as u8 + 1));
        let end = rt.cache.kv[i].part(original.2[i].1 - 1, 1);
        end.upload(&[123u8])?;
        end.read(&mut data[..1])?;
        assert_eq!(data[0], 123);
    }
    // Hold weights and placement fixed. Check every live KV/index byte,
    // the mutable recurrence, route totals and next logits after restoration.
    let input: Vec<u32> = (0..rows).map(|i| (107 + i * 41 % 8192) as u32).collect();
    let replay = |rt: &mut Runtime, borrow: bool| -> Result<_> {
        rt.cache.mutable().clear()?;
        rt.track_experts()?;
        let mut cursor = Cursor::START;
        let saved = if borrow {
            rt.begin_prompt_loan(rows + 1)?
        } else {
            None
        };
        assert_eq!(borrow, saved.is_some());
        for tile in input.chunks(rt.tile) {
            rt.chunk(&worker.pack, &mut cursor, tile, false, None, || Ok(()))?;
        }
        if let Some(saved) = saved {
            rt.end_prompt_loan(saved, Some(cursor.pos))?;
        }
        let mut snapshot = rt.cache.checkpoint(cursor)?.mutable;
        for (i, bank) in rt.cache.kv.iter().enumerate() {
            let pos = snapshot.len();
            snapshot.resize(pos + bytes + rows / 4 * 512, 0);
            bank.read(&mut snapshot[pos..pos + bytes])?;
            rt.cache
                .blocks()
                .part(i * (rt.cache.ctx / 4) * 512, rows / 4 * 512)
                .read(&mut snapshot[pos + bytes..])?;
        }
        let counts = rt.route_counts.take();
        let logits = rt.step(&worker.pack, &mut cursor, 107, true, None)?;
        Ok((
            snapshot,
            counts,
            logits.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        ))
    };
    // A last tile below 128 rows groups its routes on the host, so it needs the
    // host buffers of the permanent ring. Repeat it without the borrowed slots.
    let short_tail = |rt: &mut Runtime, borrowed: bool| -> Result<_> {
        rt.cache.mutable().clear()?;
        rt.track_experts()?;
        rt.gpu.policy.cpu_short_tiles = false;
        let saved = rt.begin_prompt_loan(rows + 1)?.context("no loan")?;
        let tile = rt.tile;
        rt.end_prompt_loan(saved, None)?;
        let ids: Vec<u32> = (0..tile + 60)
            .map(|i| (107 + i * 41 % 8192) as u32)
            .collect();
        let saved = rt.begin_prompt_loan(ids.len() + 1)?.context("no loan")?;
        assert_eq!(rt.tile, tile);
        let ring = rt.stream.as_mut().context("no staging ring")?;
        assert!(ring.slot_count() > 2 * plan::STAGE_SLOTS);
        if !borrowed {
            ring.shrink();
        }
        let mut cursor = Cursor::START;
        let mut result = Ok(());
        for tile in ids.chunks(rt.tile) {
            result = result.and_then(|()| {
                rt.chunk(&worker.pack, &mut cursor, tile, false, None, || Ok(()))
                    .map(drop)
            });
        }
        rt.end_prompt_loan(saved, result.is_ok().then_some(cursor.pos))?;
        result?;
        let ring = rt.stream.as_ref().unwrap();
        assert!(ring.slot_count() <= 2 * plan::STAGE_SLOTS);
        rt.route_counts = None;
        let logits = rt.step(&worker.pack, &mut cursor, 107, true, None)?;
        Ok(logits.into_iter().map(f32::to_bits).collect::<Vec<_>>())
    };
    ensure!(
        short_tail(rt, true)? == short_tail(rt, false)?,
        "borrowed staging slots changed a prompt with a short tail"
    );
    let a = replay(rt, false)?;
    let b = replay(rt, true)?;
    ensure!(a.0 == b.0, "cache contents differ");
    ensure!(a.1 == b.1, "route totals differ");
    ensure!(a.2 == b.2, "next logits differ");
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn deferred_prompt_injection_matches_layer_taps() -> Result<()> {
    let mut worker = elastic_worker(&[
        "--gpu-prompt-groups",
        "--early-stage",
        "--stage-16",
        "--wide-experts",
        "--prefetch-experts",
    ])?;
    // An observer must see each update immediately. Without one, the next
    // norm can absorb it. Compare every final stream bit on a partial tile.
    let ids: Vec<u32> = (0..1031).map(|i| 100 + i * 37 % 4096).collect();
    let rt = &mut worker.rt;
    let mut reference = vec![0u32; ids.len() * 8192];
    let mut actual = vec![0u32; reference.len()];
    let mut cursor = Cursor::START;
    rt.cache.mutable().clear()?;
    let mut seen = 0;
    rt.chunk(
        &worker.pack,
        &mut cursor,
        &ids,
        false,
        Some(&mut |_, _| {
            seen += 1;
            Ok(())
        }),
        || Ok(()),
    )?;
    ensure!(seen == rt.weights.layers.len());
    rt.buffers(ids.len())[0].read(&mut reference)?;
    cursor = Cursor::START;
    rt.cache.mutable().clear()?;
    rt.chunk(&worker.pack, &mut cursor, &ids, false, None, || Ok(()))?;
    rt.buffers(ids.len())[0].read(&mut actual)?;
    ensure!(
        reference == actual,
        "deferred FFN output changed prompt streams"
    );
    Ok(())
}

#[test]
fn short_prompt_placement_requires_a_substantial_reply_budget() {
    use super::generate::short_promotion;
    assert!(!short_promotion(31, 1024));
    assert!(!short_promotion(80, 192));
    assert!(!short_promotion(1023, 255));
    assert!(short_promotion(32, 256));
    assert!(short_promotion(1023, 4096));
    assert!(!short_promotion(1024, 4096));
}

fn prefill_options(extra: &[&str]) -> Result<Options> {
    let matches = Cli::command().try_get_matches_from(
        [
            "spud",
            "serve",
            "--model",
            "test.spud",
            "--stream-experts",
            "--auto-prefill",
        ]
        .into_iter()
        .chain(extra.iter().copied()),
    )?;
    let Command::Serve(mut o) = Cli::from_arg_matches(&matches)?.command else {
        unreachable!()
    };
    o.resolve_prefill(matches.subcommand().unwrap().1);
    Ok(o)
}

#[test]
fn mmq_strategies_require_grouped_wide_experts() -> Result<()> {
    let defaults = prefill_options(&[])?;
    assert!(
        !defaults.kernel_costs
            && defaults.reuse_prefill.is_none()
            && !defaults.paired_mmq
            && !defaults.split_mmq
            && !defaults.indexed_mmq
    );
    for option in [
        "--paired-mmq",
        "--split-mmq",
        "--indexed-mmq",
        "--reuse-prefill",
    ] {
        assert!(prefill_options(&[option]).is_err());
        let args = [
            "--wide-experts",
            "--gpu-prompt-groups",
            option,
            "--kernel-costs",
        ];
        assert!(prefill_options(&args)?.kernel_costs);
        assert!(
            prefill_options(&[
                "--wide-experts",
                "--gpu-prompt-groups",
                option,
                "--adaptive-mmq"
            ])
            .is_err()
        );
    }
    assert!(prefill_options(&["--wide-experts", "--gpu-prompt-groups", "--adaptive-mmq"]).is_err());
    assert!(matches!(
        defaults.refresh_mode(),
        crate::resident::mtp::RefreshMode::Sync
    ));
    assert_eq!(defaults.verify_costs, None);
    assert!(!defaults.prefill_costs);
    assert!(prefill_options(&["--prefill-costs"])?.prefill_costs);
    assert!(prefill_options(&["--prefill-costs", "--verify-costs", "1"]).is_err());
    assert_eq!(
        prefill_options(&["--verify-costs", "17"])?.verify_costs,
        Some(17)
    );
    assert!(prefill_options(&["--verify-costs", "0"]).is_err());
    for other in ["--kernel-costs", "--sync-kernel-costs"] {
        assert!(prefill_options(&["--verify-costs", "1", other]).is_err());
    }
    assert!(!defaults.sync_kernel_costs);
    assert!(prefill_options(&["--sync-kernel-costs"])?.sync_kernel_costs);
    assert!(prefill_options(&["--sync-kernel-costs", "--kernel-costs"]).is_err());
    assert_eq!(defaults.reuse_width(), 1);
    for (option, width) in [
        ("--reuse-prefill", 2),
        ("--reuse-prefill=2", 2),
        ("--reuse-prefill=4", 4),
        ("--reuse-prefill=2+4", 4),
    ] {
        let o = prefill_options(&["--wide-experts", "--gpu-prompt-groups", option])?;
        assert_eq!(o.reuse_width(), width);
        assert_eq!(
            o.reuse_prefill == Some(super::super::reuse::Schedule::FirstPair),
            option.ends_with("2+4")
        );
    }
    assert!(
        prefill_options(&["--wide-experts", "--gpu-prompt-groups", "--reuse-prefill=5"]).is_err()
    );
    let both = prefill_options(&[
        "--wide-experts",
        "--gpu-prompt-groups",
        "--split-mmq",
        "--indexed-mmq",
    ])?;
    assert!(both.split_mmq && both.indexed_mmq);
    assert!(
        prefill_options(&[
            "--wide-experts",
            "--gpu-prompt-groups",
            "--paired-mmq",
            "--split-mmq"
        ])
        .is_err()
    );
    Ok(())
}

#[test]
fn spill_fallback_disables_elastic_options_and_replay_delta() -> Result<()> {
    let mut o = prefill_options(&[
        "--fused-decode",
        "--device-routing",
        "--gpu-prompt-groups",
        "--wide-experts",
        "--elastic-experts",
        "--rolling-experts",
        "--decode-promote",
        "--dynamic-experts",
        "--window-cache",
        "--replay-delta",
        "--mtp-2",
        "--reuse-prefill",
    ])?;
    assert!(
        o.elastic_experts
            && o.rolling_experts
            && o.serving().decode_promote
            && o.dynamic_experts
            && o.serving().window_cache
            && o.serving().replay_delta
            && o.reuse_prefill.is_some()
    );
    o.apply_spill_fallback();
    assert!(
        !o.elastic_experts
            && !o.rolling_experts
            && !o.serving().decode_promote
            && !o.dynamic_experts
            && !o.serving().window_cache
            && !o.serving().replay_delta
            && o.reuse_prefill.is_none()
    );
    Ok(())
}

#[test]
fn phase_f_flags_support_auto_mode_and_reject_invalid_combinations() -> Result<()> {
    let parse_serve = |extra: &[&str]| -> Result<(Options, clap::ArgMatches)> {
        let matches = Cli::command().try_get_matches_from(
            ["spud", "serve", "--model", "test.spud"]
                .into_iter()
                .chain(extra.iter().copied()),
        )?;
        let Command::Serve(o) = Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let sub = matches.subcommand().unwrap().1.clone();
        Ok((o, sub))
    };

    // Automatic mode: no manual kernel/depth flags required.
    let (copy, args) = parse_serve(&["--mtp-copy"])?;
    copy.check_startup(&args)?;
    assert_eq!(copy.mtp_copy, Some(mtp::CopyMode::History));
    assert!(!copy.limits.manual_mode(copy.depth, &args));
    let (adaptive, args) = parse_serve(&["--mtp-copy=adaptive"])?;
    adaptive.check_startup(&args)?;
    assert_eq!(adaptive.mtp_copy, Some(mtp::CopyMode::Adaptive));
    assert!(!adaptive.limits.manual_mode(adaptive.depth, &args));
    assert!(parse_serve(&["--mtp-copy=unknown"]).is_err());
    let mut manual = vec![
        "--stream-experts",
        "--fused-decode",
        "--device-routing",
        "--gpu-prompt-groups",
        "--wide-experts",
        "--elastic-experts",
        "--replay-delta",
        "--mtp-2",
        "--mtp-copy=adaptive",
        "--clear-expert-history",
    ];
    for extra in [&[][..], &["--mtp-vocab", "full"]] {
        let (options, args) = parse_serve(&[manual.as_slice(), extra].concat())?;
        assert!(
            options
                .check_startup(&args)
                .unwrap_err()
                .to_string()
                .contains("--mtp-vocab adaptive")
        );
    }
    manual.extend(["--mtp-vocab", "adaptive"]);
    let (options, args) = parse_serve(&manual)?;
    options.check_startup(&args)?;
    for bad in [
        &["--mtp-copy", "--replay-delta=false"][..],
        &["--mtp-copy", "--no-mtp"],
        &[
            "--mtp-copy",
            "--device-routing",
            "--fused-decode",
            "--mtp-1",
        ],
        &[
            "--mtp-copy",
            "--device-routing",
            "--fused-decode",
            "--ngram",
        ],
    ] {
        assert!(parse_serve(bad)?.0.reject_conflicts().is_err(), "{bad:?}");
    }
    let (mut auto, sub) = parse_serve(&[
        "--replay-delta",
        "--prefill-loan",
        "--window-cache",
        "--gpu-sampling",
    ])?;
    assert!(!auto.limits.manual_mode(auto.depth, &sub));
    assert!(auto.validate_resolved().is_err());

    // Simulate profile resolution enabling tuned automatic mode.
    auto.limits.profile.set_status("applied");
    auto.depth.two = true;
    let keep_loan = auto.limits.kernels.prefill_loan;
    auto.limits.kernels = plan::automatic::streamed(plan::KvValue::Q8, false, auto.limits.kernels);
    auto.limits.kernels.prefill_loan = keep_loan;
    auto.elastic_experts = true;
    auto.validate_resolved()?;

    // Startup rejects these pairs. Given as false, the same switch passes.
    for bad in [
        &[
            "--fused-decode",
            "--device-routing",
            "--mtp-5",
            "--replay-delta",
        ][..],
        &[
            "--fused-decode",
            "--device-routing",
            "--ngram-5",
            "--replay-delta",
        ],
        &[
            "--fused-decode",
            "--device-routing",
            "--mtp-2",
            "--ngram-5",
            "--replay-delta",
        ],
        &["--stream-experts", "--cpu-short-tiles", "--prefill-loan"],
        &[
            "--fused-decode",
            "--device-routing",
            "--mtp-2",
            "--gpu-top20",
            "--gpu-sampling",
        ],
    ] {
        assert!(parse_serve(bad)?.0.reject_conflicts().is_err(), "{bad:?}");
        let (switch, rest) = bad.split_last().unwrap();
        let off = format!("{switch}=false");
        let args: Vec<_> = rest.iter().copied().chain([off.as_str()]).collect();
        parse_serve(&args)?.0.validate_resolved()?;
    }

    // Manual/no-profile validation rejects missing prerequisites.
    for bad in [
        &["--replay-delta"][..],
        &[
            "--fused-decode",
            "--device-routing",
            "--mtp-2",
            "--replay-delta",
        ],
        &["--prefill-loan"],
        &["--fused-decode", "--device-routing", "--prefill-loan"],
        &["--stream-experts", "--gpu-prompt-groups", "--prefill-loan"],
    ] {
        let (o, _) = parse_serve(bad)?;
        assert!(o.validate_resolved().is_err(), "{bad:?}");
    }
    Ok(())
}

/// A worker on a saved profile or the planner defaults in this draft mode.
fn tuned_options(mode: &str, extra: &[&str]) -> Result<Options> {
    let matches = Cli::command().try_get_matches_from(
        ["spud", "serve", "--model", "test.spud"]
            .iter()
            .chain(extra),
    )?;
    let Command::Serve(mut o) = Cli::from_arg_matches(&matches)?.command else {
        unreachable!()
    };
    let l = &mut o.limits;
    l.profile.automatic_loan = !plan::tune::pinned(matches.subcommand().unwrap().1, "prefill_loan");
    l.kernels.prefill_loan |= l.profile.automatic_loan;
    let loan = l.kernels.prefill_loan;
    l.kernels = plan::automatic::streamed(plan::KvValue::Q8, false, l.kernels);
    l.kernels.prefill_loan = loan;
    l.profile.set_status("applied");
    l.profile.serving = plan::automatic::serving(mode);
    o.depth.two = mode.starts_with("mtp-2");
    o.resolve_prefill(matches.subcommand().unwrap().1);
    Ok(o)
}

#[test]
fn saved_switches_apply_only_where_supported_and_flags_win() -> Result<()> {
    let run = |mode: &str, extra: &[&str]| -> Result<[bool; 4]> {
        let mut o = tuned_options(mode, extra)?;
        o.configure()?;
        let s = o.serving();
        Ok([
            s.window_cache,
            s.replay_delta,
            s.gpu_sampling,
            s.decode_promote,
        ])
    };
    for (mode, expected) in [
        ("mtp-2", [true; 4]),
        ("off", [false, false, true, false]),
        ("mtp-2+ngram", [false; 4]),
        ("dflash2", [false; 4]),
    ] {
        assert_eq!(run(mode, &[])?, expected, "{mode}");
        // An explicit switch wins over the saved value either way.
        assert!(!run(mode, &["--gpu-sampling=false"])?[2]);
        assert!(run(mode, &["--gpu-sampling"])?[2]);
        assert!(!run(mode, &["--window-cache=false"])?[0]);
        assert!(run(mode, &["--window-cache"])?[0]);
        assert!(!run(mode, &["--replay-delta=false"])?[1]);
        assert!(!run(mode, &["--decode-promote=false"])?[3]);
        assert!(run(mode, &["--decode-promote"])?[3]);
    }
    // The other device sampler replaces the default.
    let older = [
        "--fused-decode",
        "--device-routing",
        "--mtp-2",
        "--gpu-top20",
    ];
    assert!(!run("mtp-2", &older)?[2]);
    // A saved switch without its verifier turns off. Only a flag may fail.
    let mut o = tuned_options("mtp-2", &[])?;
    o.depth.two = false;
    o.configure()?;
    assert!(!o.serving().replay_delta);
    assert!(run("off", &["--replay-delta"]).is_err());
    // Manual kernels and --no-profile stay as they were.
    let mut o = prefill_options(&["--no-profile"])?;
    o.limits.profile.serving = plan::automatic::serving("mtp-2");
    o.configure()?;
    assert_eq!(o.serving(), Default::default());
    Ok(())
}

#[test]
fn a_spill_turns_the_saved_cache_switches_off() -> Result<()> {
    let mut o = tuned_options("mtp-2", &[])?;
    o.configure()?;
    o.apply_spill_fallback();
    let s = o.serving();
    assert!(!s.window_cache && !s.replay_delta && !s.decode_promote && s.gpu_sampling);
    // Tuning loads other layouts with the same options. The next one may
    // hold every expert in mapped RAM again.
    o.configure()?;
    assert_eq!(o.serving(), plan::automatic::serving("mtp-2"));
    // A flag survives both steps, on or off.
    let mut o = tuned_options("mtp-2", &["--window-cache=false", "--replay-delta"])?;
    o.configure()?;
    o.apply_spill_fallback();
    assert!(!o.serving().replay_delta);
    o.configure()?;
    assert!(!o.serving().window_cache && o.serving().replay_delta);
    Ok(())
}

#[test]
fn shared_prompt_tiles_keep_the_q8_kernels_after_a_spill() -> Result<()> {
    let args = ["--wide-experts", "--gpu-prompt-groups"];
    for (reuse, q8) in [(None, false), (Some("--reuse-prefill"), true)] {
        let mut o = prefill_options(&args.into_iter().chain(reuse).collect::<Vec<_>>())?;
        o.configure()?;
        assert_eq!(o.limits.kernels.q8_prompt, q8);
        o.apply_spill_fallback();
        assert!(o.reuse_prefill.is_none() && o.limits.kernels.q8_prompt == q8);
    }
    Ok(())
}

#[test]
fn a_saved_loan_never_stops_the_server() -> Result<()> {
    let attempts = |extra: &[&str]| -> Result<(Vec<(bool, u64)>, bool)> {
        let mut o = tuned_options("mtp-2", extra)?;
        let mut seen = vec![];
        let started = o.startup_plan(|o| {
            seen.push((o.limits.kernels.prefill_loan, o.limits.prefill_chunk));
            ensure!(
                !o.limits.kernels.prefill_loan,
                plan::CapacityExceeded("host deficit".into())
            );
            Ok(())
        });
        Ok((seen, started.is_ok()))
    };
    let tile = tuned_options("mtp-2", &[])?.limits.prefill_chunk;
    assert_eq!(attempts(&[])?, (vec![(true, tile), (false, tile)], true));
    // An explicit loan is a requirement, like an explicit tile.
    assert_eq!(attempts(&["--prefill-loan"])?, (vec![(true, tile)], false));
    assert_eq!(
        attempts(&["--prefill-loan=false"])?,
        (vec![(false, tile)], true)
    );
    // The loan costs no VRAM, so a VRAM shortage only narrows the tile.
    let mut o = tuned_options("mtp-2", &[])?;
    o.limits.prefill_chunk = plan::BASE_TILE;
    o.allow_smaller_tile = true;
    o.startup_plan(|o| {
        ensure!(o.limits.kernels.prefill_loan, "the loan was dropped");
        if o.limits.prefill_chunk == plan::BASE_TILE {
            let e = anyhow::Error::new(plan::CapacityExceeded("plan".into()));
            return Err(e.context(plan::GpuShort(1)));
        }
        Ok(())
    })?;
    Ok(())
}

#[test]
fn auto_tiles_retry_only_capacity_errors_and_release_the_ceiling() -> Result<()> {
    let mut o = prefill_options(&["--auto-gpu-experts", "2850"])?;
    let mut attempts = vec![];
    o.startup_plan(|o| {
        attempts.push((o.limits.prefill_chunk, o.limits.gpu_experts));
        ensure!(
            attempts.len() > 1,
            plan::CapacityExceeded("host deficit".into())
        );
        Ok(())
    })?;
    assert_eq!(attempts, [(8192, Some(2850)), (4096, None)]);
    assert_eq!(o.auto_gpu_experts, Some(2850));
    assert!(o.try_smaller_tile());
    assert_eq!(o.limits.prefill_chunk, 2048);
    assert!(!o.try_smaller_tile());
    let mut o = prefill_options(&["--auto-gpu-experts", "2850"])?;
    assert!(
        o.startup_plan::<()>(|_| anyhow::bail!("bad model"))
            .is_err()
    );
    assert_eq!(o.limits.prefill_chunk, 8192);
    Ok(())
}

#[test]
fn capped_host_deficit_can_reach_2k_without_leaking_trial_counts() -> Result<()> {
    let mut o = prefill_options(&["--auto-gpu-experts", "2800"])?;
    let mut tiles = Vec::new();
    o.startup_plan(|o| {
        tiles.push((o.limits.prefill_chunk, o.limits.gpu_experts));
        o.limits.gpu_experts = Some(2500);
        ensure!(
            tiles.len() == 3,
            plan::CapacityExceeded("after server overhead".into())
        );
        Ok(())
    })?;
    assert_eq!(tiles, [(8192, Some(2800)), (4096, None), (2048, None)]);
    assert_eq!(o.limits.gpu_experts, None);
    assert_eq!(o.auto_gpu_experts, Some(2800));
    assert_eq!(o.limits.ctx, 262144);
    assert!(!o.try_smaller_tile());
    let mut fixed = prefill_options(&["--gpu-experts", "2400"])?;
    assert!(!fixed.try_smaller_tile());
    assert_eq!(fixed.limits.gpu_experts, Some(2400));
    Ok(())
}

#[test]
fn auto_tiles_respect_pins_on_planning_and_bandwidth_retry() -> Result<()> {
    let mut o = prefill_options(&["--auto-gpu-experts", "2400"])?;
    o.startup_plan(|_| Ok(()))?;
    assert!(o.try_smaller_tile());
    assert_eq!((o.limits.prefill_chunk, o.limits.gpu_experts), (4096, None));
    assert_eq!(
        prefill_options(&["--gpu-experts", "2400"])?
            .limits
            .prefill_chunk,
        4096
    );
    for tile in ["512", "4096", "6144", "8192"] {
        let mut o = prefill_options(&["--auto-gpu-experts", "2850", "--prefill-chunk", tile])?;
        let mut calls = 0;
        assert!(
            o.startup_plan::<()>(|_| {
                calls += 1;
                anyhow::bail!(plan::CapacityExceeded("GPU deficit".into()))
            })
            .is_err()
        );
        assert_eq!(calls, 1);
        assert!(!o.try_smaller_tile());
        assert_eq!(o.limits.prefill_chunk, tile.parse::<u64>()?);
    }
    Ok(())
}

#[test]
fn full_startup_sweep_requires_explicit_opt_in() -> Result<()> {
    assert!(!prefill_options(&[])?.tune_on_start);
    assert!(!prefill_options(&["--no-auto-tune"])?.tune_on_start);
    assert!(prefill_options(&["--tune-on-start"])?.tune_on_start);
    assert!(prefill_options(&["--tune-on-start", "--no-auto-tune"]).is_err());
    Ok(())
}

#[test]
fn strict_read_floor_and_waiting_budget_are_opt_in() -> Result<()> {
    let defaults = prefill_options(&[])?;
    assert_eq!(defaults.min_vram_gb_s, 0);
    assert_eq!(defaults.queue_output_tokens, None);
    let fixed = prefill_options(&[
        "--gpu-experts",
        "2300",
        "--min-vram-gb-s",
        "400",
        "--queue-output-tokens",
        "0",
    ])?;
    assert_eq!(fixed.min_vram_gb_s, 400);
    assert_eq!(fixed.queue_output_tokens, Some(0));
    assert!(!fixed.can_replan());
    assert!(
        prefill_options(&["--auto-gpu-experts", "2500", "--min-vram-gb-s", "400"])?.can_replan()
    );
    Ok(())
}

#[test]
fn pin_retry_drops_mapped_embedding_before_tile() -> Result<()> {
    let mut options = prefill_options(&[])?;
    options.limits.map_embedding = true;
    let tile = options.limits.prefill_chunk;
    assert!(options.shed_mapping());
    assert!(!options.limits.map_embedding && options.limits.prefill_chunk == tile);
    assert!(!options.shed_mapping());
    Ok(())
}

#[test]
fn startup_memory_retry_respects_placement_intent() -> Result<()> {
    assert!(prefill_options(&["--no-profile"])?.can_replan());
    assert!(prefill_options(&["--auto-gpu-experts", "2500"])?.can_replan());
    assert!(prefill_options(&["--gpu-mib", "4096", "--host-mib", "8192"])?.can_replan());
    for args in [
        &["--gpu-experts", "0"][..],
        &["--gpu-experts", "2300"],
        &["--check-bandwidth"],
        &["--balance-experts", "--fused-decode", "--device-routing"],
    ] {
        assert!(!prefill_options(args)?.can_replan(), "{args:?}");
    }
    Ok(())
}

#[test]
fn small_dxgi_margins_are_reported() {
    let mib = 1u64 << 20;
    let mut pressure = plan::GpuPressure::default();
    pressure.observe(13910 * mib);
    // 423 MiB slowed MTP-2 decode at 8K tiles; 528 MiB did not.
    assert_eq!(pressure.reload_bytes(423 * mib), Some(217 * mib));
    assert_eq!(pressure.reload_bytes(528 * mib), None);
    assert_eq!(pressure.reload_bytes(512 * mib), None);
    assert_eq!(pressure.reload_bytes(0), Some(640 * mib));
    pressure.observe(13210 * mib);
    assert_eq!(pressure.reload_bytes(528 * mib), Some(300 * mib));
}

#[test]
fn bandwidth_retries_are_bounded_and_respect_host_capacity() {
    assert_eq!(next_placement(2700, 0, 0), Some(2400));
    assert_eq!(next_placement(2700, 2600, 0), Some(2600));
    assert_eq!(next_placement(2600, 2600, 1), None);
    assert_eq!(next_placement(0, 0, 0), None);
    assert_eq!(next_placement(1, 0, 2), Some(0));
    assert_eq!(next_placement(2400, 0, 3), None);
}

#[test]
#[ignore = "requires gfx1201, verified SPUD_TEST_MODEL and spare VRAM"]
fn dynamic_loan_recall() -> Result<()> {
    // Match the startup configuration before HIP is loaded in the child.
    // Other GPU tests in this process may already have initialized HIP.
    const CHILD: &str = "SPUD_TEST_DYNAMIC_LOAN_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args(["--ignored", "--nocapture", "dynamic_loan_recall"])
            .env(CHILD, "1")
            .env("GPU_RESOURCE_CACHE_SIZE", "0")
            .status()?;
        ensure!(status.success(), "dynamic loan worker failed: {status}");
        return Ok(());
    }
    let model = std::env::var("SPUD_TEST_MODEL")?;
    let matches = Cli::command().try_get_matches_from([
        "spud",
        "serve",
        "--model",
        &model,
        "--trust-verified",
        "--no-profile",
        "--ctx",
        "65536",
        "--gpu-experts",
        "2500",
        "--fused-decode",
        "--stream-experts",
        "--device-routing",
        "--packed-kv",
        "--elastic-experts",
        "--dynamic-experts",
        "--prefill-chunk",
        "2048",
    ])?;
    let Command::Serve(options) = Cli::from_arg_matches(&matches)?.command else {
        unreachable!()
    };
    let mut worker = Worker::load(options, matches.subcommand().unwrap().1)?;
    let rt = &mut worker.rt;
    let mut heat = residency::Heat::new();
    heat.observe(&vec![vec![1; 256]; 40], 32);
    let scores = heat.scores();
    rt.heat = Some(heat);
    let replay = |rt: &mut Runtime| -> Result<Vec<u32>> {
        rt.cache.mutable().clear()?;
        let mut cursor = Cursor::START;
        let logits = rt.step(&worker.pack, &mut cursor, chat::START, true, None)?;
        Ok(logits.into_iter().map(f32::to_bits).collect())
    };
    let normal = rt.lend(&scores, 32768)?;
    let expected = replay(rt)?;
    rt.recall()?;
    for remaining in [512, 0] {
        let initial = hip::readings()?;
        rt.dynamic.begin(None);
        let extra = rt.lend(&scores, 32768)?;
        assert!(extra.dynamic > 0);
        assert_eq!(extra.capacity, normal.capacity + extra.dynamic);
        assert_eq!(replay(rt)?, expected);
        let before = hip::readings()?;
        rt.release_dynamic(remaining)?;
        let after = hip::readings()?;
        eprintln!(
            "{} slots, DXGI {} -> {} -> {}",
            extra.dynamic, initial.dxgi_used, before.dxgi_used, after.dxgi_used
        );
        assert!(after.dxgi_used + rt.dynamic.bytes as u64 <= before.dxgi_used);
        assert!(rt.gpu.dynamic_pool().is_none());
        assert_eq!(rt.loan.as_ref().unwrap().replica_count(), normal.capacity);
        let refreshed = rt.refresh_on(None, 256)?;
        assert_eq!(refreshed.reused, normal.capacity);
        assert_eq!(refreshed.dynamic, 0);
        assert_eq!(replay(rt)?, expected);
        rt.recall()?;
    }
    Ok(())
}

pub(super) fn elastic_worker(extra: &[&str]) -> Result<Worker> {
    let model = std::env::var("SPUD_TEST_MODEL")?;
    let matches = Cli::command().try_get_matches_from(
        [
            "spud",
            "serve",
            "--model",
            &model,
            "--trust-verified",
            "--no-profile",
            "--ctx",
            "65536",
            "--gpu-experts",
            "2500",
            "--fused-decode",
            "--stream-experts",
            "--device-routing",
            "--packed-kv",
            "--elastic-experts",
            "--prefill-chunk",
            "2048",
        ]
        .into_iter()
        .chain(extra.iter().copied()),
    )?;
    let Command::Serve(options) = Cli::from_arg_matches(&matches)?.command else {
        unreachable!()
    };
    Worker::load(options, matches.subcommand().unwrap().1)
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn inline_copies_are_private_until_success() -> Result<()> {
    use crate::resident::{Prediction, PrefillPlacement, ShortPlacement};
    let mut worker = elastic_worker(&[
        "--mtp-2",
        "--rolling-experts",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--gpu-prompt-groups",
    ])?;
    let ids: Vec<_> = (100..211).collect();
    let mut cursor = worker.resume(&ids)?;
    worker.rt.track_experts()?;
    worker.rt.heat = Some(residency::Heat::for_model(&worker.pack.spec));
    let mut placement = ShortPlacement {
        copies: residency::InlineCopies::new(&worker.rt, ids.len() + 1, &Default::default())?,
        ..Default::default()
    };
    let mut checks = 0;
    let result = worker.rt.forward(
        &worker.pack,
        &mut cursor,
        (&ids, &[]),
        Prediction::Prefill(PrefillPlacement::Promote(
            &mut placement,
            &mut worker.moving,
        )),
        None,
        || {
            checks += 1;
            ensure!(checks < 24, "cancel inline prompt");
            Ok(())
        },
    );
    assert_eq!(result.unwrap_err().to_string(), "cancel inline prompt");
    assert_eq!(cursor.pos, 0);
    assert!(!placement.copies.unwrap().ready.is_empty());
    worker.recover_request(None)?;
    assert!(worker.rt.loan.is_none());

    let request = serde_json::json!({
        "model":"spud","max_tokens":256,"temperature":0,"reasoning_effort":"off",
        "messages":[{"role":"user","content": "Count from 1 to 10 in ascending order as a single line of numbers separated by a comma and a space. Output only the numbers and separators."}]
    });
    let (reply, cold) = bench::turn(&mut worker, &request)?;
    assert_eq!(cold["short_placement"]["inline"], true);
    let kept = cold["copies"]["reused"].as_u64().unwrap();
    assert!(kept > 0 && kept <= cold["prefill_stream"]["triples"].as_u64().unwrap());
    assert_eq!(cold["prefill_stream"]["replica_bytes"], 0);

    // Borrow the suffix after a longer turn. Interrupt the next short tile
    // only after it has read replicas, then retry through the normal API.
    let mut long = request.clone();
    long["max_tokens"] = 32.into();
    long["messages"][0]["content"] = format!(
        "{} Count from 1 to 10.",
        (1..300)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
    .into();
    let (_, extended) = bench::turn(&mut worker, &long)?;
    assert!((1024..=2048).contains(&extended["prompt"].as_u64().unwrap()));
    assert!(
        extended["prefill_stream"]["replica_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    let (prompt, _, _) = worker.prepare(&mut serde_json::from_value(request.clone())?)?;
    let mut cursor = worker.resume(&prompt.ids)?;
    let ids = &prompt.ids[..prompt.ids.len() - 1];
    let previous = worker.rt.loan.as_mut().unwrap().release_slots(true);
    worker.rt.track_experts()?;
    worker.rt.heat = Some(residency::Heat::for_model(&worker.pack.spec));
    let mut placement = ShortPlacement {
        copies: residency::InlineCopies::new(&worker.rt, ids.len() + 1, &previous)?,
        ..Default::default()
    };
    let before = worker.rt.stream.as_ref().unwrap().replica_bytes;
    let mut checks = 0;
    let result = worker.rt.forward(
        &worker.pack,
        &mut cursor,
        (ids, &[]),
        Prediction::Prefill(PrefillPlacement::Promote(
            &mut placement,
            &mut worker.moving,
        )),
        None,
        || {
            checks += 1;
            ensure!(checks < 36, "cancel replica read");
            Ok(())
        },
    );
    assert_eq!(result.unwrap_err().to_string(), "cancel replica read");
    assert_eq!(cursor.pos, 0);
    assert!(placement.copies.unwrap().ready.is_empty());
    assert!(worker.rt.stream.as_ref().unwrap().replica_bytes > before);
    worker.recover_request(None)?;
    let (retried, _) = bench::turn(&mut worker, &request)?;
    assert_eq!(reply["choices"], retried["choices"]);
    worker.switch_workspace(Some(47));
    worker.rt.recall()?;
    worker.allow_reversible_placement = false;
    let (plain, control) = bench::turn(&mut worker, &request)?;
    assert_eq!(control["copies"]["reused"], 0);
    assert_eq!(reply["choices"], plain["choices"]);
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn short_placement_reuses_and_restores_gpu_slots() -> Result<()> {
    let mut worker = elastic_worker(&[
        "--mtp-2",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--gpu-prompt-groups",
    ])?;
    let input = |text: &str, limit| {
        serde_json::json!({"model":"spud","max_tokens":limit,"temperature":0,
            "reasoning_effort":"off","messages":[{"role":"user","content":text}]})
    };
    let task = input(
        "In the following list of colours, which is the first colour? Red, blue, yellow, orange. Reply with just the single colour.",
        256,
    );
    let (first, cold) = bench::turn(&mut worker, &task)?;
    ensure!(cold["swaps"].as_u64().unwrap() > 0);
    ensure!(cold["short_placement"]["inline"] == true);
    let (again, reuse) = bench::turn(&mut worker, &task)?;
    ensure!(reuse["cached"] == 0 && reuse["swaps"] == 0);
    ensure!(reuse["short_placement"]["retained_pairs"] == cold["swaps"]);
    ensure!(again["choices"] == first["choices"]);
    // Unlike bench::turn, keep the last checkpoint for a real retry.
    let mut request = serde_json::from_value(task.clone())?;
    let (prompt, limit, stops) = worker.prepare(&mut request)?;
    let (retry, hit) = Reply::benchmark(&request, |reply| {
        worker.generate(&request, reply, prompt, limit, stops, (Instant::now(), 0.))
    })?;
    ensure!(hit["cached"].as_u64().unwrap() > 0 && hit["swaps"] == 0);
    ensure!(hit.get("short_placement").is_none() && first["choices"] == retry["choices"]);

    // Exercise grouped prefill with a previous map and a different ranking.
    let grouped = input(&format!("{} Name a colour.", " blue".repeat(148)), 256);
    let (changed, fresh) = bench::turn(&mut worker, &grouped)?;
    ensure!(fresh["short_placement"]["retained_pairs"].as_u64().unwrap() > 0);
    ensure!(fresh["short_placement"]["inline"] == false);
    let quick = input("Name a colour.", 16);
    let (warm, small) = bench::turn(&mut worker, &quick)?;
    ensure!(small["swaps"] == 0 && worker.reusable_placement);
    worker.switch_workspace(Some(42));
    ensure!(worker.prefix.is_none() && !worker.reusable_placement);
    let (restored, _) = bench::turn(&mut worker, &quick)?;
    ensure!(worker.rt.weights.layers.iter().all(|l| l.slots.is_none()));
    ensure!(warm["choices"] == restored["choices"]);
    let (plain, _) = bench::turn(&mut worker, &grouped)?;
    ensure!(changed["choices"] == plain["choices"]);

    // With the original layout, the same prompt must stage more weights.
    worker.switch_workspace(Some(43));
    worker.allow_reversible_placement = false;
    let (control, original) = bench::turn(&mut worker, &task)?;
    ensure!(control["choices"] == first["choices"]);
    let staged = |r: &serde_json::Value| r["prefill_stream"]["weight_bytes"].as_u64().unwrap();
    ensure!(staged(&cold) < staged(&original));
    Ok(())
}

/// Paired gate and up tiles must stage ahead like separate ones. Fixed groups
/// upload every host expert, so skipping the prefetch moves fewer triples.
/// Only the Q8 kernels know both for one encoding, the FP16 ones pair it.
#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn paired_tiles_prefetch_with_the_same_results() -> Result<()> {
    let mut worker = elastic_worker(&[
        "--wide-experts",
        "--stage-16",
        "--early-stage",
        "--prefetch-experts",
        "--gpu-prompt-groups",
        "--q8-prompt",
    ])?;
    let ids: Vec<u32> = (0..2048).map(|i| (107 + i * 41 % 8192) as u32).collect();
    let host = 40 * 256 - worker.gpu_experts;
    let mut run = |paired| -> Result<_> {
        let rt = &mut worker.rt;
        rt.gpu.policy.paired_mmq = paired;
        rt.cache.mutable().clear()?;
        let before = rt.stream.as_ref().unwrap().triples;
        let mut cursor = Cursor::START;
        let logits = rt.chunk(&worker.pack, &mut cursor, &ids, true, None, || Ok(()))?;
        let staged = rt.stream.as_ref().unwrap().triples - before;
        let bits: Vec<_> = logits.into_iter().map(f32::to_bits).collect();
        Ok((staged, bits, rt.cache.checkpoint(cursor)?.mutable))
    };
    let separate = run(false)?;
    let paired = run(true)?;
    assert_eq!((separate.0, paired.0), (host, host));
    ensure!(separate == paired, "paired tiles changed the result");
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn a_promoted_placement_serves_the_next_prompt() -> Result<()> {
    let mut worker = elastic_worker(&[
        "--mtp-2",
        "--rolling-experts",
        "--decode-promote",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--gpu-prompt-groups",
    ])?;
    let input = |text: &str, limit| {
        serde_json::json!({"model":"spud","max_tokens":limit,"temperature":0,
            "reasoning_effort":"off","messages":[{"role":"user","content":text}]})
    };
    let long = input(
        &format!(
            "{} Write the numbers from one to two hundred as words.",
            " blue".repeat(1200)
        ),
        1024,
    );
    let short = input(
        "Name a colour and explain your choice in one sentence.",
        256,
    );
    let (_, first) = bench::turn(&mut worker, &long)?;
    ensure!(first["decode_move"]["swaps"].as_u64().unwrap_or(0) > 0);
    ensure!(worker.reusable_placement);
    let (kept, warm) = bench::turn(&mut worker, &short)?;
    ensure!(warm["cached"] == 0);
    ensure!(warm["short_placement"]["retained_pairs"].as_u64().unwrap() > 0);
    // The placement must not show in the answer.
    worker.switch_workspace(Some(7));
    let (fresh, cold) = bench::turn(&mut worker, &short)?;
    ensure!(cold["short_placement"]["retained_pairs"] == 0);
    ensure!(kept["choices"] == fresh["choices"]);
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn long_placement_reuses_only_inside_one_workspace() -> Result<()> {
    let mut worker = elastic_worker(&[
        "--mtp-2",
        "--rolling-experts",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--gpu-prompt-groups",
    ])?;
    let task = serde_json::json!({"model":"spud","max_tokens":96,"temperature":0,
        "reasoning_effort":"off","messages":[{"role":"user",
        "content":format!("{} Count from one to one hundred.", " blue".repeat(1200))}]});
    let (first, cold) = bench::turn(&mut worker, &task)?;
    ensure!(cold["swaps"].as_u64().unwrap() > 0 && cold["retained_pairs"] == 0);
    let (again, warm) = bench::turn(&mut worker, &task)?;
    ensure!(warm["cached"] == 0 && warm["swaps"] == 0);
    ensure!(warm["retained_pairs"] == cold["swaps"]);
    ensure!(first["choices"] == again["choices"]);
    worker.switch_workspace(Some(42));
    let (reset, fresh) = bench::turn(&mut worker, &task)?;
    ensure!(fresh["retained_pairs"] == 0 && fresh["swaps"] == cold["swaps"]);
    ensure!(first["choices"] == reset["choices"]);
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn server_mtp_survives_long_sampled_and_cached_requests() -> Result<()> {
    let mut worker = elastic_worker(&[
        "--mtp-2",
        "--kv-k",
        "q8",
        "--kv-v",
        "q8",
        "--stage-16",
        "--gpu-prompt-groups",
        "--map-embedding",
        "--prefetch-experts",
    ])?;
    let task = serde_json::json!({"model":"spud","max_tokens":8,"temperature":0,
        "reasoning_effort":"off","messages":[{"role":"user",
        "content":format!("{} Name one colour.", " blue".repeat(1200))}]});
    let (first, cold) = bench::turn(&mut worker, &task)?;
    ensure!(cold["speculation"] == "mtp-2" && worker.draft.is_some());
    ensure!(worker.prefix.as_ref().unwrap().draft_snapshot.is_some());
    let mut request = serde_json::from_value(task.clone())?;
    let (prompt, limit, stops) = worker.prepare(&mut request)?;
    let (retry, hit) = Reply::benchmark(&request, |reply| {
        worker.generate(&request, reply, prompt, limit, stops, (Instant::now(), 0.))
    })?;
    ensure!(hit["cached"].as_u64().unwrap() > 0 && hit["speculation"] == "mtp-2");
    ensure!(first["choices"] == retry["choices"]);
    for legacy in [None, Some(false), Some(true)] {
        let mut sampled = task.clone();
        sampled["temperature"] = 0.7.into();
        sampled["seed"] = 42.into();
        sampled["messages"][0]["content"] =
            format!("{} Count from one to ten in English.", " blue".repeat(1200)).into();
        if let Some(flag) = legacy {
            sampled["mtp_sampling"] = flag.into();
        }
        let (_, report) = bench::turn(&mut worker, &sampled)?;
        ensure!(report["speculation"] == "mtp-2" && report["greedy"] == false);
        ensure!(report["mtp"]["proposed"].as_u64().unwrap_or(0) > 0);
        ensure!(worker.prefix.as_ref().unwrap().draft_snapshot.is_some());
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn cold_requests_reuse_tail_copies() -> Result<()> {
    let mut worker = elastic_worker(&[])?;
    let body = |prompt: &str| {
        serde_json::json!({"model":"spud","max_tokens":48,"temperature":0,"reasoning_effort":"off",
            "messages":[{"role":"user","content":prompt}]})
    };
    // A cold request keeps the previous conversation's tail copies that
    // its own reservation offers. Without them it must upload everything.
    for promote in [false, true] {
        let (a, b) = if promote {
            let pad = " blue".repeat(1024);
            let prompt = |id| {
                body(&format!(
                    "Test {id}: Remember ORCHID7294.{pad}\nReturn the code only."
                ))
            };
            (prompt(1), prompt(2))
        } else {
            (
                body("Name the colours of the rainbow in order."),
                body("Write two sentences about the sea at night."),
            )
        };
        bench::turn(&mut worker, &a)?;
        let (reused, warm) = bench::turn(&mut worker, &b)?;
        bench::turn(&mut worker, &a)?;
        worker.rt.recall()?;
        let (fresh, cold) = bench::turn(&mut worker, &b)?;
        ensure!(warm["cached"] == 0 && cold["cached"] == 0);
        ensure!((warm["swaps"].as_u64().unwrap() > 0) == promote);
        ensure!(warm["copies"]["reused"].as_u64() > Some(0) && cold["copies"]["reused"] == 0);
        ensure!(warm["copies"]["capacity"] == cold["copies"]["capacity"]);
        ensure!(reused["choices"] == fresh["choices"] && warm["generated"] == cold["generated"]);
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201, a verified vision pack, PNG and new output directory"]
fn vision_logits() -> Result<()> {
    use crate::resident::vision::{Device, prompt};
    let model = std::env::var("SPUD_TEST_MODEL")?;
    let path = std::path::PathBuf::from(std::env::var("SPUD_TEST_IMAGE")?);
    let dir = std::path::PathBuf::from(std::env::var("SPUD_VISION_TRACE")?);
    std::fs::create_dir(&dir)?;
    let matches = Cli::command().try_get_matches_from([
        "spud",
        "serve",
        "--model",
        &model,
        "--trust-verified",
        "--no-profile",
        "--ctx",
        "4096",
        "--gpu-mib",
        "12288",
        "--fused-decode",
        "--stream-experts",
        "--device-routing",
        "--prefill-chunk",
        "128",
    ])?;
    let Command::Serve(options) = Cli::from_arg_matches(&matches)?.command else {
        unreachable!()
    };
    let mut worker = Worker::load(options, matches.subcommand().unwrap().1)?;
    let mut run = |device| -> Result<Vec<f32>> {
        let (ids, images) = prompt(
            &worker.pack,
            &path,
            "Read all text shown in this image. Output only the text.",
            None,
        )?;
        if device == Device::Cpu {
            std::fs::write(
                dir.join("ids.txt"),
                ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "),
            )?;
        }
        worker.rt.gpu.images = images;
        worker.rt.encode_images(&worker.pack, device, || {
            guard(&hip::readings()?, worker.headroom)
        })?;
        let mut cursor = worker.resume(&ids)?;
        let (&last, body) = ids.split_last().unwrap();
        for tile in body.chunks(worker.rt.tile) {
            worker
                .rt
                .chunk(&worker.pack, &mut cursor, tile, false, None, || Ok(()))?;
        }
        worker.rt.step(&worker.pack, &mut cursor, last, true, None)
    };
    let cpu = run(Device::Cpu)?;
    let gpu = run(Device::Gpu)?;
    let replay = run(Device::Gpu)?;
    assert_eq!(gpu, replay);
    eprintln!(
        "CPU / HIP top IDs {} / {}, relative L2 {}",
        crate::best(&cpu),
        crate::best(&gpu),
        crate::relative(&cpu, &gpu)
    );
    for (file, values) in [("spud.bin", &cpu), ("spud-hip.bin", &gpu)] {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join(file), data)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201 and verified SPUD_TEST_MODEL"]
fn serve_prefix_logits() -> Result<()> {
    let model = std::env::var("SPUD_TEST_MODEL")?;
    let matches = Cli::command().try_get_matches_from([
        "spud",
        "serve",
        "--model",
        &model,
        "--trust-verified",
        "--no-profile",
        "--ctx",
        "4096",
        "--gpu-mib",
        "12288",
    ])?;
    let cli = Cli::from_arg_matches(&matches)?;
    let Command::Serve(options) = cli.command else {
        unreachable!()
    };
    let mut worker = Worker::load(options, matches.subcommand().unwrap().1)?;
    let compare = |worker: &mut Worker, ids: &[u32], expected_start: usize| -> Result<Vec<u32>> {
        let mut cursor = worker.resume(ids)?;
        assert_eq!(cursor.pos, expected_start);
        for tile in ids[cursor.pos..ids.len() - 1].chunks(worker.rt.tile) {
            worker
                .rt
                .chunk(&worker.pack, &mut cursor, tile, false, None, || Ok(()))?;
        }
        let snapshot = worker.rt.cache.checkpoint(cursor)?;
        let logits = worker
            .rt
            .step(&worker.pack, &mut cursor, *ids.last().unwrap(), true, None)?;
        worker.prefix = Some(Prefix {
            tools: false,
            ids: ids.to_vec(),
            live: cursor,
            snapshot,
            draft_snapshot: None,
            prompt_heat: None,
        });
        Ok(logits.into_iter().map(f32::to_bits).collect())
    };
    let a = [chat::START, 8678, 198, 760];
    let b = [chat::START, 8678, 198, chat::END, 6511, 314, 9338, 369];
    let extended = [chat::START, 8678, 198, 760, 6511, 314, 9338, 369];
    let cold_b = compare(&mut worker, &b, 0)?;
    worker.prefix = None;
    // The live state of `a` has decoded its last token alone. A decode step
    // rounds differently from a prompt tile, so the cold run does the same.
    let mut cursor = worker.resume(&extended)?;
    let mut cold_ext = vec![];
    for range in [0..3, 3..4, 4..7, 7..8] {
        let tile = &extended[range];
        cold_ext = worker
            .rt
            .chunk(&worker.pack, &mut cursor, tile, true, None, || Ok(()))?;
    }
    let cold_ext: Vec<_> = cold_ext.into_iter().map(f32::to_bits).collect();
    compare(&mut worker, &a, 0)?;
    // Roll back across a completed group to three pending index keys.
    assert_eq!(compare(&mut worker, &b, 3)?, cold_b);
    assert_eq!(compare(&mut worker, &b, 7)?, cold_b);
    compare(&mut worker, &a, 0)?;
    assert_eq!(compare(&mut worker, &extended, 4)?, cold_ext);
    // A different system prefix cannot inherit the previous recurrence.
    compare(&mut worker, &[chat::START, 846, 198, 760], 0)?;
    assert_eq!(compare(&mut worker, &b, 0)?, cold_b);
    Ok(())
}

// A checkpoint can leave a single prompt row to evaluate. Its answer must be the
// cold one wherever earlier requests have moved the experts.
#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn cached_single_row_ignores_expert_placement() -> Result<()> {
    let mut w = elastic_worker(&["--rolling-experts", "--mtp-2"])?;
    let request: Completion = serde_json::from_value(serde_json::json!({
        "model":"spud","temperature":0,"max_tokens":48,
        "messages":[{"role":"user","content":"unused"}]
    }))?;
    let mut moved = false;
    let mut ask = |ids: &[u32], cached: usize| -> Result<serde_json::Value> {
        let prompt = Prompt {
            ids: ids.to_vec(),
            thinking: false,
        };
        let (data, m) = Reply::benchmark(&request, |reply| {
            w.generate(&request, reply, prompt, 48, vec![], (Instant::now(), 0.))
        })?;
        assert_eq!(m["cached"], cached);
        moved |= m["swaps"].as_u64().unwrap() > 0;
        Ok(data["choices"].clone())
    };
    let cycle = |ids: &[u32], n| ids.iter().copied().cycle().take(n).collect::<Vec<_>>();
    let a = cycle(&[760, 6511, 314, 248044, 198, 13, 9338, 369, 16], 4098);
    let b = cycle(&[314, 760, 198, 13, 9338, 369, 16, 6511], 5120);
    let cold = ask(&a, 0)?;
    ask(&b, 0)?;
    assert_eq!(ask(&a, 0)?, cold);
    ask(&b, 0)?;
    // Leaves a checkpoint two tokens before the end of `a`.
    let mut fork = a[..4097].to_vec();
    fork[4096] = 42;
    ask(&fork, 0)?;
    assert_eq!(ask(&a, 4096)?, cold);
    assert!(moved, "no request moved an expert");
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 and verified SPUD_TEST_MODEL"]
fn auxiliary_error_restores_live_cursor() -> Result<()> {
    let mut w = elastic_worker(&["--mtp-2", "--map-embedding", "--mtp-refresh", "async"])?;
    let task = serde_json::json!({"model":"spud","max_tokens":4,"temperature":0,
        "tools":[{"type":"function","function":{"name":"run"}}],
        "messages":[{"role":"user","content":" blue".repeat(1200)}]});
    let (first, _) = bench::turn(&mut w, &task)?;
    let live = w.prefix.as_ref().unwrap().live;
    let before = w.rt.cache.checkpoint(live)?;
    let draft = w.draft_checkpoint()?;
    // The benchmark channel holds only two frames. Keep it unread to cancel
    // an actual auxiliary turn after it has overwritten the live cache.
    let mut aux = serde_json::from_value(serde_json::json!({
        "model":"spud","stream":true,"temperature":0,"max_tokens":12,
        "messages":[{"role":"user","content":" orange".repeat(200)}]
    }))?;
    let (input, limit, stops) = w.prepare(&mut aux)?;
    let stalled = Reply::benchmark(&aux, |reply| {
        w.generate(&aux, reply, input, limit, stops, (Instant::now(), 0.))
    });
    ensure!(stalled.unwrap_err().to_string().contains("not reading"));
    ensure!(w.prefix.as_ref().unwrap().live == live);
    ensure!(
        before.mutable == w.rt.cache.checkpoint(live)?.mutable && draft == w.draft_checkpoint()?
    );
    let saved = w.save_for_auxiliary(200, 8)?.unwrap();
    w.rt.cache.mutable().clear()?;
    w.restore_draft(None)?;
    w.recover_request(Some(saved))?;
    ensure!(w.prefix.as_ref().unwrap().live == live);
    ensure!(
        before.mutable == w.rt.cache.checkpoint(live)?.mutable && draft == w.draft_checkpoint()?
    );
    let mut request = serde_json::from_value(task)?;
    let (prompt, limit, stops) = w.prepare(&mut request)?;
    let (retry, metrics) = Reply::benchmark(&request, |reply| {
        w.generate(&request, reply, prompt, limit, stops, (Instant::now(), 0.))
    })?;
    ensure!(first["choices"] == retry["choices"] && metrics["cached"].as_u64().unwrap() >= 1023);
    Ok(())
}

#[test]
fn missing_thoughts_only_match_exact_assistant_history() {
    use crate::chat::{IM_END, THINK, THINK_END};
    let live = [42, THINK, 123, THINK_END, 7, IM_END, THINK, 9, THINK_END, 8];
    let mut prompt = vec![
        42, THINK, THINK_END, 7, IM_END, THINK, THINK_END, 8, IM_END, 4,
    ];
    let mut changed = prompt.clone();
    changed[7] = 3;
    assert!(!restore_reasoning(&mut changed, &live, 100, |_| false));
    assert!(!restore_reasoning(&mut prompt, &live, 11, |_| false));
    assert!(restore_reasoning(&mut prompt, &live, 12, |_| false));
    assert!(prompt.starts_with(&live));
}

#[test]
fn recovery_failure_preserves_pressure_classification() {
    use crate::resident::run::MemoryPressure;
    let primary = anyhow::Error::new(MemoryPressure::Host);
    let error = generate::recovery_error(primary, anyhow::anyhow!("cleanup fence"));
    assert!(error.downcast_ref::<MemoryPressure>().is_some());
    assert!(format!("{error:#}").contains("cleanup fence"));
}

#[test]
fn fit_context_restores_private_reasoning_and_reprices_output() -> Result<()> {
    use crate::chat::{IM_END, THINK, THINK_END};
    let live = [42, THINK, 101, 102, THINK_END, 99, 7];
    let omitted = vec![42, THINK, THINK_END, 7, IM_END, 8];
    for (fit, limit, hit) in [
        (true, Some(100), true),
        (true, None, true),
        (false, None, true),
        (false, Some(3), false),
    ] {
        let request: Completion = serde_json::from_value(serde_json::json!({
            "model":"spud","messages":[],"fit_context":fit,"max_tokens":limit,
            "prompt_cache_key":"same_untrusted_public_key"
        }))?;
        assert_eq!(request.reasoning_budget(10, None), None);
        let mut ids = omitted.clone();
        let max = request.reasoning_budget(10, Some(5)).unwrap();
        assert_eq!(restore_reasoning(&mut ids, &live, max, |id| id == 99), hit);
        if hit {
            assert!(ids.starts_with(&live));
            assert_eq!(request.limit(10, ids.len())?, 1);
        } else {
            assert_eq!(ids, omitted);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires verified Qwen4 and gfx1201"]
fn three_tier_sampled_replay() -> Result<()> {
    let mut baseline = [None, None];
    for cap in ["32768", "1360", "0", "fault"] {
        let inject = cap == "fault";
        crate::resident::gpu::FAIL_NEXT_WEIGHT_MAP.set(inject);
        let mapped = if inject { "32768" } else { cap };
        let mut w = elastic_worker(&["--mtp-2", "--gpu-prompt-groups", "--mapped-mib", mapped])?;
        assert!(!crate::resident::gpu::FAIL_NEXT_WEIGHT_MAP.take());
        assert_eq!(w.rt.tile, 2048);
        if inject || cap == "0" {
            ensure!(
                w.rt.weights
                    .layers
                    .iter()
                    .all(|l| l.host.values().all(|m| !m.data.pinned()))
            );
        }
        let spill = cap != "32768";
        assert_eq!(w.rt.gpu.spill.is_some(), spill);
        if cap == "1360" {
            ensure!(w.rt.weights.layers.iter().any(|layer| {
                layer
                    .host
                    .values()
                    .any(|m| m.data.pinned() && m.overflow.is_some())
            }));
        }
        for (i, prompt) in [" abc".repeat(53), " orange".repeat(208)]
            .into_iter()
            .enumerate()
        {
            let task = serde_json::json!({"model":"spud","temperature":0.7,"top_k":20,"top_p":0.9,"seed":42,"max_tokens":8,
                "messages":[{"role":"user","content":prompt}]});
            let (data, metrics) = bench::turn(&mut w, &task)?;
            if spill {
                ensure!(
                    metrics["pageable_upload_bytes"]
                        .as_u64()
                        .unwrap_or_default()
                        > 0
                );
            }
            let choice = data["choices"].clone();
            assert_eq!(*baseline[i].get_or_insert_with(|| choice.clone()), choice);
        }
        w.rt.drain_inflight()?;
    }
    Ok(())
}

// 65,536 positions cannot lend to a 4,096-row tile, but to one of 2,048 rows.
#[test]
fn default_loan_is_reconsidered_after_startup_tile_retry() -> Result<()> {
    let mut o = tuned_options("mtp-2", &["--ctx", "65536", "--auto-gpu-experts", "2500"])?;

    let can_lend = |tile: usize| {
        plan::workspace::prompt_layout(
            65536 * 1088,
            (tile + 129) * 1088,
            plan::tune::workspace(65536, tile, true).0,
            tile,
            tile * plan::EXCHANGE_FLOATS as usize / 2048,
        )
        .is_some()
    };

    assert!(!can_lend(4096));
    assert!(can_lend(2048));

    o.limits.profile.set_status("default");
    o.limits.prefill_chunk = 4096;
    o.limits.kernels.prefill_loan = can_lend(4096);
    assert!(o.allow_smaller_tile);
    assert!(o.limits.profile.automatic_loan);

    let actual = o.startup_plan(|o| {
        let tile = o.limits.prefill_chunk;
        ensure!(
            tile <= 2048,
            plan::CapacityExceeded("host deficit after expert ceiling".into())
        );
        Ok((tile, o.limits.kernels.prefill_loan))
    })?;

    assert_eq!(actual, (2048, true));
    Ok(())
}
