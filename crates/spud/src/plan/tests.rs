use super::*;
use crate::{Cli, Command};

fn simulate(args: &[&str]) -> Budgets {
    use clap::Parser;
    let cmd = Cli::try_parse_from(
        [
            "spud",
            "plan",
            "--model",
            "x.spud",
            "--simulate-gpu-mib",
            "16384",
            "--simulate-host-mib",
            "32768",
        ]
        .into_iter()
        .chain(args.iter().copied()),
    )
    .unwrap();
    let Command::Plan(options) = cmd.command else {
        unreachable!()
    };
    Budgets::new(
        &options.limits,
        options.simulate_gpu_mib.zip(options.simulate_host_mib),
    )
    .unwrap()
}

#[test]
fn rdna4_defaults_and_overrides() {
    use clap::Parser;
    let parse =
        |flags: &[&str]| Cli::try_parse_from(["spud", "plan", "--model", "x"].iter().chain(flags));
    for flags in [
        &[][..],
        &["--rdna4"],
        &["--wmma-scores"],
        &["--exact-scores"],
        &["--rdna4", "--exact-scores"],
        &["--exact-scores", "--rdna4"],
        &["--packed-kv"],
        &["--fp32-scan"],
        &["--q8-prompt"],
        &["--stream-experts", "--wide-experts"],
        &["--fused-decode", "--device-routing"],
        &["--cpu-activations", "fp32"],
    ] {
        let Command::Plan(opts) = parse(flags).unwrap().command else {
            unreachable!()
        };
        let k = opts.limits.kernels;
        assert!(k.rdna4);
        assert_eq!(k.wmma_scores, !flags.contains(&"--exact-scores"));
        assert_eq!(k.fused_decode, flags.contains(&"--fused-decode"));
        assert_eq!(k.device_routing, flags.contains(&"--device-routing"));
        assert_eq!(k.fp32_scan, flags.contains(&"--fp32-scan"));
        assert_eq!(k.q8_prompt, flags.contains(&"--q8-prompt"));
        let cpu = if flags.contains(&"fp32") {
            CpuActivations::Fp32
        } else {
            CpuActivations::Q8K
        };
        assert_eq!(opts.limits.cpu_activations, cpu);
    }
    assert!(parse(&["--device-routing"]).is_err());
    assert!(parse(&["--wide-experts"]).is_err());
    assert!(parse(&["--exact-scores", "--wmma-scores"]).is_err());
}

#[cfg(feature = "hip")]
#[test]
fn inference_commands_share_score_defaults() {
    use clap::CommandFactory;
    for (action, extra) in [
        ("plan", &[][..]),
        ("resident", &["--tokens", "16"]),
        ("serve", &[]),
        ("bench", &["--suite", "acceptance"]),
        ("bench", &["--suite", "tune"]),
    ] {
        for flags in [&[][..], &["--exact-scores"]] {
            let m = Cli::command()
                .try_get_matches_from(
                    ["spud", action, "--model", "x"]
                        .iter()
                        .chain(extra)
                        .chain(flags),
                )
                .unwrap();
            let args = m.subcommand().unwrap().1;
            assert!(args.get_flag("rdna4"));
            assert_eq!(args.get_flag("wmma_scores"), flags.is_empty());
            assert_eq!(
                args.get_one::<CpuActivations>("cpu_activations"),
                Some(&CpuActivations::Q8K)
            );
        }
    }
}

#[test]
fn caps_and_zero_headroom_remaining() {
    let b = simulate(&[]);
    assert_eq!(b.gpu_cap, 16384 * MIB - 16384 * MIB / 10);
    assert_eq!(b.host_headroom, 2048 * MIB);
    assert_eq!(b.host_available, 30720 * MIB);
    let b = simulate(&["--host-headroom-mib", "4096"]);
    assert_eq!(b.host_available, 28672 * MIB);
    let b = simulate(&["--gpu-mib", "32768", "--host-headroom-mib", "40000"]);
    assert_eq!(b.gpu_available, 16384 * MIB);
    assert_eq!(b.host_available, 0);
    assert!(mib(u64::MAX).is_err());
}

#[test]
fn host_capacity_prices_only_new_allocations() -> Result<()> {
    use clap::Parser;
    let cli = Cli::try_parse_from([
        "spud",
        "plan",
        "--model",
        "x",
        "--host-mib",
        "8192",
        "--host-headroom-mib",
        "2048",
        "--audit-memory",
    ])?;
    let Command::Plan(options) = cli.command else {
        unreachable!()
    };
    assert!(options.audit_memory);
    let l = options.limits;
    assert_eq!(l.host_available(16384 * MIB, 1024 * MIB)?, 7168 * MIB);
    assert_eq!(l.host_available(4096 * MIB, 1024 * MIB)?, 2048 * MIB);
    assert_eq!(l.host_available(1024 * MIB, 0)?, 0);
    assert_eq!(l.host_available(16384 * MIB, 9000 * MIB)?, 0);
    Ok(())
}

#[test]
fn cache_and_recurrent_state() {
    let r = Reserve::new(262144, 512, 8);
    assert_eq!(r.kv_q8, 2_852_126_720);
    assert_eq!(r.recurrence, 60 * MIB);
    assert_eq!(r.ple_cache_and_staging, 64 * MIB);
    assert_eq!(r.prefill_tile, 512);
    let large = Reserve::new(262144, 8192, 8);
    assert_eq!(large.prefill_tile, 8192);
    assert!(large.gpu_scratch > r.gpu_scratch);
    let control = Reserve::new(262144, BASE_TILE, 8);
    // 46,080 floats per row above 4K: about 0.70 GB more than 4K rows.
    assert_eq!(
        large.gpu_scratch - control.gpu_scratch,
        (8192 * 46080 - 4096 * 49152) * 4
    );
    assert_eq!(large.gpu_scratch, Reserve::new(262144, 8193, 8).gpu_scratch);
    assert!(large.gpu_scratch > Reserve::new(262144, 2048, 8).gpu_scratch);
    assert_eq!(Reserve::new(3, 512, 8).prefill_tile, 3);
    assert_eq!(Reserve::new(4096, 1, 8).prefill_tile, 1);
    let before = Reserve::new(3, 512, 8);
    let after = Reserve::new(4, 512, 8);
    assert_eq!(after.index - before.index, 5120);
    assert_eq!(after.convolution, before.convolution);
    assert!(after.gpu_scratch > before.gpu_scratch);
}

#[test]
fn four_bit_cache_only_reduces_target_storage() {
    use clap::Parser;
    let args = ["spud", "plan", "--model", "x", "--kv-v", "q4"];
    let cli = Cli::try_parse_from(args).unwrap();
    let Command::Plan(opts) = cli.command else {
        unreachable!()
    };
    assert_eq!(opts.limits.kernels.kv_v, KvValue::Q4);
    let nv = [
        "spud", "plan", "--model", "x", "--kv-k", "nvfp4", "--kv-v", "nvfp4",
    ];
    let cli = Cli::try_parse_from(nv).unwrap();
    let Command::Plan(nv) = cli.command else {
        unreachable!()
    };
    assert_eq!(nv.limits.kernels.kv_v, KvValue::Nvfp4);
    assert_eq!(nv.limits.kv_k, nv.limits.kernels.kv_v.key());
    assert!(Cli::try_parse_from(["spud", "plan", "--model", "x", "--kv-k", "q4"]).is_err());
    let weights = Weights {
        prefix: (0..=COUNT as u64).map(|n| n * MIB).collect(),
        experts: COUNT as u64 * MIB,
        active_mtp: 593886208,
        ..Weights::default()
    };
    let b = simulate(&[]);
    let mut planner = Planner {
        kernels: opts.limits.kernels,
        cpu_activations: CpuActivations::Q8K,
        weights: &weights,
        budget: &b,
        chunk: 4096,
        threads: 8,
        fixed: Some(3270),
    };
    for ctx in [4, 2053, 262144, 1048576] {
        planner.kernels.kv_v = KvValue::Q8;
        let q8 = planner.place(ctx);
        planner.kernels.kv_v = KvValue::Q4;
        let q4 = planner.place(ctx);
        assert_eq!(q8.reserve.kv_q8, ctx * 10 * 1088);
        assert_eq!(q8.reserve.kv_q4, 0);
        assert_eq!(q4.reserve.kv_q8 + q4.reserve.kv_q4, ctx * 10 * 832);
        assert_eq!(q8.gpu_required - q4.gpu_required, ctx * 10 * 256);
        assert_eq!(q8.reserve.index, q4.reserve.index);
        assert_eq!(q8.reserve.mtp_cache, q4.reserve.mtp_cache);
        assert_eq!(q8.reserve.verify_states, q4.reserve.verify_states);
        assert_eq!(q8.host_required, q4.host_required);
        planner.kernels.kv_v = KvValue::Nvfp4;
        let nv = planner.place(ctx);
        assert_eq!(nv.reserve.kv_q8 + nv.reserve.kv_q4, 0);
        assert_eq!(nv.reserve.kv_nvfp4, ctx * 10 * 576);
        assert_eq!(q8.gpu_required - nv.gpu_required, ctx * 10 * 512);
        assert_eq!(q8.reserve.index, nv.reserve.index);
        assert_eq!(q8.reserve.mtp_gpu(), nv.reserve.mtp_gpu());
        assert_eq!(q8.host_required, nv.host_required);
    }
}

#[test]
fn streamed_workspace_covers_full_pairs_and_score_batches() {
    // Eight experts can all route every token. Include partial MMQ
    // groups, the packer's dead rows and at least one 1M-context score row.
    for n in 128usize..=MAX_TILE as usize {
        let meta = 4 * (8 * n + 3 * 8 * n.div_ceil(16));
        for triple in [1664 * 1024, 2248 * 1024] {
            assert!(stage_bytes(n, triple, 8) / STAGE_SLOTS >= 8 * triple + meta);
            assert!(stage_bytes(n, triple, 16) / STAGE_SLOTS >= 16 * triple + meta + 8 * 12);
            assert!(stage_bytes(n, triple, 16).is_multiple_of(64));
        }
        let r = Reserve::new(1 << 20, n as u64, 8);
        let quant = (10 << 20).max((8 * n + 64) * 64 * 36);
        let work = (r.gpu_scratch as usize - quant) / 4 - 13056 * n;
        assert!(work >= n * (3088 + 8 * 2048 + 16 + 8 * 1028));
        assert!(work >= n * 16008 + (1 << 18));
    }
}

#[test]
fn short_tile_staging_tracks_effective_rows_and_layout() {
    let triple = balance::TRIPLE as u64;
    let weights = Weights {
        experts: COUNT as u64 * triple,
        prefix: (0..=COUNT as u64).map(|n| n * triple).collect(),
        largest_triple: triple,
        ..Weights::default()
    };
    let budget = simulate(&[]);
    let mut planner = Planner {
        kernels: Kernels {
            rdna4: true,
            stream_experts: true,
            ..Kernels::default()
        },
        cpu_activations: CpuActivations::Q8K,
        weights: &weights,
        budget: &budget,
        chunk: 128,
        threads: 8,
        fixed: Some(0),
    };
    for rows in [1, 2, 64, 127, 128] {
        planner.chunk = rows;
        planner.kernels.cpu_short_tiles = false;
        let gpu = planner.place(4096);
        planner.kernels.cpu_short_tiles = true;
        let cpu = planner.place(4096);
        let bytes = stage_bytes(rows as usize, triple as usize, 8) as u64;
        assert_eq!(gpu.reserve.expert_staging, if rows > 1 { bytes } else { 0 });
        assert_eq!(
            cpu.reserve.expert_staging,
            if rows >= 128 { bytes } else { 0 }
        );
        if (2..128).contains(&rows) {
            assert_eq!(gpu.gpu_required - cpu.gpu_required, bytes);
            assert_eq!(
                gpu.host_required - cpu.host_required,
                bytes + rows * 2048 * 4
            );
        }
    }
    assert_eq!(planner.place(64).reserve.expert_staging, 0);
    planner.kernels.cpu_short_tiles = false;
    assert!(planner.place(64).reserve.expert_staging > 0);
    planner.kernels.stream_experts = false;
    assert_eq!(planner.place(64).reserve.expert_staging, 0);
}

#[test]
fn whole_mixed_experts_and_optional_components() {
    use spud_format::layout::{Encoding, Layout};
    let tensor = |name: &str, role, stored_bytes| Tensor {
        name: name.into(),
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
        tensor("table", Role::Ple, 20000 * MIB),
        tensor("mtp", Role::Mtp, 500 * MIB),
        tensor("vision", Role::Vision, 1000 * MIB),
        tensor("main", Role::Decoder, 2048 * MIB),
    ];
    for layer in 0..40 {
        for size in [1, 1, 1 + layer % 2] {
            tensors.push(tensor(
                &format!("blk.{layer}.w"),
                Role::Expert,
                size * 256 * MIB,
            ));
        }
    }
    let w = Weights::from_tensors(&tensors).unwrap();
    assert_eq!(w.decoder, 2048 * MIB);
    assert_eq!(&w.prefix[..4], &[0, 3 * MIB, 7 * MIB, 10 * MIB]);
    #[cfg(feature = "hip")]
    {
        assert_eq!(host_floor(&tensors, 3, 3 * MIB - 1).unwrap(), 3);
        assert_eq!(host_floor(&tensors, 3, 3 * MIB).unwrap(), 2);
        assert_eq!(host_floor(&tensors, 3, 7 * MIB).unwrap(), 1);
        assert_eq!(host_floor(&tensors, 3, 10 * MIB).unwrap(), 0);
        assert_eq!(release(&tensors, 3, 0).unwrap(), 3);
        assert_eq!(release(&tensors, 3, 1).unwrap(), 2);
        assert_eq!(release(&tensors, 3, 3 * MIB).unwrap(), 2);
        assert_eq!(release(&tensors, 3, 3 * MIB + 1).unwrap(), 1);
        assert_eq!(release(&tensors, 3, 7 * MIB).unwrap(), 1);
        assert_eq!(release(&tensors, 3, 11 * MIB).unwrap(), 0);
    }
    assert_eq!(w.prefix[COUNT], w.experts);
    assert_eq!(w.largest_triple, 4 * MIB);
    let mut b = simulate(&[]);
    let mut planner = Planner {
        kernels: Kernels {
            rdna4: true,
            stream_experts: true,
            ..Kernels::default()
        },
        cpu_activations: CpuActivations::Q8K,
        weights: &w,
        budget: &b,
        chunk: 128,
        threads: 8,
        fixed: Some(0),
    };
    let streamed = planner.place(4096);
    planner.kernels.cpu_short_tiles = true;
    assert!(planner.place(64).reserve.expert_staging > 0);
    planner.kernels.cpu_short_tiles = false;
    planner.kernels.fused_decode = true;
    planner.kernels.device_routing = true;
    let routed = planner.place(4096);
    planner.kernels.stage_16 = true;
    let larger = planner.place(4096);
    assert_eq!(larger.reserve.expert_staging, 4 * (16 * 4 * MIB + 65536));
    assert_eq!(larger.reserve.host_staging, 4 * 65536);
    assert_eq!(larger.host_required, routed.host_required);
    assert_eq!(larger.gpu_required - routed.gpu_required, 128 * MIB);
    planner.kernels.prefetch_experts = true;
    let ahead = planner.place(4096);
    assert_eq!(
        ahead.gpu_required,
        larger.gpu_required + larger.reserve.expert_staging
    );
    assert_eq!(
        ahead.host_required,
        larger.host_required + larger.reserve.host_staging
    );
    let mut mapped = Weights::from_tensors(&tensors).unwrap();
    mapped.mapped_embedding = 128 * MIB;
    let offload = Planner {
        weights: &mapped,
        ..planner
    }
    .place(4096);
    assert_eq!(
        offload.gpu_required + mapped.mapped_embedding,
        ahead.gpu_required
    );
    assert_eq!(
        offload.host_required,
        ahead.host_required + mapped.mapped_embedding
    );
    planner.kernels.prefetch_experts = false;
    assert_eq!(
        routed.host_required + 128 * MIB,
        streamed.host_required + 121 * 65536
    );
    planner.kernels.host_gather = true;
    let gathered = planner.place(4096);
    assert_eq!(
        gathered.reserve.host_staging,
        gathered.reserve.expert_staging
    );
    assert_eq!(gathered.host_required, larger.host_required + 256 * MIB);
    assert_eq!(routed.gpu_required, streamed.gpu_required + 40 * 256);
    let staging = 4 * (8 * 4 * MIB + 65536);
    let reserve = Reserve::new(4096, 128, 8);
    assert_eq!(streamed.reserve.expert_staging, staging);
    assert_eq!(streamed.reserve.vision_host, 512 * MIB);
    assert_eq!(reserve.vision_host, 0);
    assert_eq!(streamed.reserve.gpu_scratch, reserve.gpu_scratch + staging);
    assert_eq!(
        streamed.reserve.host_scratch,
        reserve.host_scratch + VISION_HOST + EXCHANGE_FLOATS * 4 + staging + 128 * 2048 * 4
    );
    let place = |budget: &Budgets, fixed| {
        Planner {
            kernels: Kernels::default(),
            cpu_activations: CpuActivations::Fp32,
            weights: &w,
            budget,
            chunk: 512,
            threads: 8,
            fixed,
        }
        .place(4096)
    };
    let min = place(&b, Some(0)).gpu_required;
    b.gpu_available = min + 7 * MIB - 1;
    assert_eq!(place(&b, None).gpu_experts, 1);
    assert_eq!(place(&b, Some(2)).gpu_deficit, 1);
    // Fewer GPU experts only help while RAM has room for them.
    let mut short = place(&b, Some(2));
    assert!(short.host_deficit > 0 && !short.shortage().is::<GpuShort>());
    (short.host_deficit, short.shared_deficit) = (0, 0);
    let error = short.shortage();
    assert_eq!(error.downcast_ref::<GpuShort>().unwrap().0, 1);
    assert!(error.is::<CapacityExceeded>());
    b.gpu_available += 1;
    assert_eq!(place(&b, None).gpu_experts, 2);
    assert!(place(&b, None).host_deficit > 0);
    b.gpu_available = min + w.experts;
    let p = place(&b, None);
    assert!(p.fits() && p.cpu_experts == 0);
    assert_eq!(p.host_required, p.reserve.host_scratch + 64 * MIB);
}

#[test]
fn mtp_reserves_weights_cache_and_all_outcomes_before_placement() {
    let mut b = simulate(&[]);
    let mut weights = Weights {
        decoder: 2048 * MIB,
        experts: COUNT as u64 * MIB,
        prefix: (0..=COUNT as u64).map(|n| n * MIB).collect(),
        largest_triple: MIB,
        ..Weights::default()
    };
    let place = |weights: &Weights, budget: &Budgets, fixed| {
        Planner {
            kernels: Kernels {
                rdna4: true,
                stream_experts: true,
                fused_decode: true,
                device_routing: true,
                ..Default::default()
            },
            cpu_activations: CpuActivations::Q8K,
            weights,
            budget,
            chunk: 2048,
            threads: 8,
            fixed,
        }
        .place(262144)
    };
    let plain = place(&weights, &b, Some(3270));
    weights.ngram = true;
    let lookup = place(&weights, &b, Some(3270));
    assert_eq!(lookup.gpu_required - plain.gpu_required, 198491136);
    assert_eq!(lookup.host_required - plain.host_required, NGRAM_BYTES);
    assert_eq!(lookup.reserve.mtp_cache + lookup.reserve.mtp_weights, 0);
    weights.ngram = false;
    weights.active_mtp = 593886208;
    let p = place(&weights, &b, Some(3270));
    assert_eq!(p.reserve.mtp_cache, 318767616);
    assert_eq!(p.reserve.verify_states, 198491136);
    assert_eq!(p.gpu_required - plain.gpu_required, 1111144960);
    weights.ngram = true;
    let combined = place(&weights, &b, Some(3270));
    assert_eq!(combined.gpu_required, p.gpu_required);
    assert_eq!(combined.host_required - p.host_required, NGRAM_BYTES);
    weights.wide_draft = true;
    let five = place(&weights, &b, Some(3270));
    assert_eq!(five.reserve.verify_states, 2 * p.reserve.verify_states);
    assert_eq!(
        five.gpu_required,
        combined.gpu_required + p.reserve.verify_states
    );
    weights.wide_draft = false;
    weights.ngram = false;
    assert!(p.host_required - plain.host_required >= 2048 * 8192 * 4);
    b.gpu_available = p.gpu_required - 1;
    assert_eq!(place(&weights, &b, Some(3270)).gpu_deficit, 1);
    assert_eq!(place(&weights, &b, None).gpu_experts, 3269);
}

#[test]
fn find_exact_context_boundary_without_overriding_placement() {
    let w = Weights {
        decoder: 2048 * MIB,
        experts: COUNT as u64 * MIB,
        prefix: (0..=COUNT as u64).map(|n| n * MIB).collect(),
        ..Weights::default()
    };
    let mut b = simulate(&[]);
    fn plan<'a>(weights: &'a Weights, budget: &'a Budgets) -> Planner<'a> {
        Planner {
            kernels: Kernels::default(),
            cpu_activations: CpuActivations::Fp32,
            weights,
            budget,
            chunk: 128,
            threads: 8,
            fixed: Some(0),
        }
    }
    b.gpu_available = plan(&w, &b).place(128003).gpu_required;
    assert_eq!(plan(&w, &b).largest_fit(262144), 128003);
    assert_eq!(plan(&w, &b).place(1).gpu_experts, 0);
    b.host_available = 0;
    assert_eq!(plan(&w, &b).largest_fit(262144), 0);
}

#[cfg(feature = "hip")]
#[test]
fn skew_preserves_exact_mixed_layer_price() {
    let bytes = std::array::from_fn(|i| if i % 4 == 0 { 150 } else { 100 });
    let mut counts = vec![0; 40 * 256];
    for i in 0..40 {
        counts[i * 256..i * 256 + if i == 1 { 128 } else { 32 }].fill(20);
    }
    let slots = skew_slots(2600, bytes, &counts).unwrap();
    assert_eq!(slots.iter().sum::<usize>(), 2600);
    assert!(slots[1] > 65);
    assert_eq!(
        slots
            .iter()
            .zip(bytes)
            .map(|(s, b)| *s as u64 * b)
            .sum::<u64>(),
        65 * bytes.iter().sum::<u64>()
    );
    assert_eq!(
        skew_slots(2600, bytes, &vec![0; 40 * 256]).unwrap(),
        [65; 40]
    );
}

#[test]
fn plan_only_rechecks_capacity_after_defaults() {
    let mut state = profile::State::default();
    let short = || Err(CapacityExceeded("host deficit".into()).into());
    state.status = "missing";
    assert!(plan_defaults(&mut state, short()).is_err());
    state.status = "tuning";
    let invalid = anyhow::anyhow!("unsupported hardware");
    assert!(plan_defaults(&mut state, Err(invalid)).is_err());
    assert_eq!(state.status, "tuning");
    plan_defaults(&mut state, short()).unwrap();
    assert_eq!(state.status, "default");
    assert!(state.active());
    state.status = "applied";
    plan_defaults(&mut state, Ok(())).unwrap();
    assert_eq!(state.status, "applied");
}

// Moving experts to RAM can take the room of the loan after the first check.
#[cfg(feature = "hip")]
#[test]
fn replan_can_drop_an_automatic_loan() -> Result<()> {
    use clap::Parser;
    use spud_format::{
        Inventory, ModelSpec,
        graph::Features,
        layout::{Encoding, Layout},
    };
    use spud_reference::{WeightReader, WeightSource};

    struct Pack(Inventory, ModelSpec);

    impl WeightSource for Pack {
        fn inventory(&self) -> &Inventory {
            &self.0
        }
        fn spec(&self) -> &ModelSpec {
            &self.1
        }
        fn reader(&self) -> Result<Box<dyn WeightReader>> {
            unreachable!()
        }
        fn main_bytes(&self) -> Result<u64> {
            Ok(self.0.tensors.iter().map(|t| t.stored_bytes).sum())
        }
    }

    let features = Features {
        mtp: false,
        vision: false,
    };
    let tensors = (0..=40)
        .map(|i| Tensor {
            name: format!("blk.{i}.weight"),
            role: if i == 40 { Role::Decoder } else { Role::Expert },
            stored_bytes: if i == 40 {
                4096 * MIB
            } else {
                256 * balance::TRIPLE as u64
            },
            dims: vec![],
            encoding: Encoding::Q4_K,
            layout: Layout::BlockLe,
            source: 0,
            offset: 0,
            sha256: String::new(),
        })
        .collect();

    let pack = Pack(
        Inventory {
            model: spud_format::graph::MODEL.into(),
            features,
            required: vec![],
            graph_sha256: String::new(),
            sources: vec![],
            ple: None,
            ple_sha256: String::new(),
            tokenizer: Default::default(),
            tensors,
        },
        spud_format::families::qwen4::spec(features),
    );

    let Command::Plan(mut o) = Cli::try_parse_from([
        "spud",
        "plan",
        "--model",
        "unused.spud",
        "--simulate-gpu-mib",
        "16384",
        "--simulate-host-mib",
        "32768",
        "--gpu-mib",
        "9216",
        "--host-mib",
        "15000",
        "--ctx",
        "65536",
        "--prefill-chunk",
        "2048",
        "--threads",
        "4",
    ])?
    .command
    else {
        unreachable!()
    };

    o.limits.kernels = automatic::streamed(KvValue::Q8, false, Kernels::default());
    o.limits.profile.status = "applied";
    o.limits.profile.experts = Some(2500);
    o.limits.profile.automatic_loan = true;

    let probe = |o: &Options| {
        let mut report = Value::Null;
        calculate(
            &pack,
            &o.limits,
            Some((o, &mut report)),
            o.depth,
            None,
            true,
        )
    };

    let (control, _) = probe(&o)?;
    assert_eq!(control.gpu_experts, 2269);

    o.limits.kernels.prefill_loan = true;
    let (actual, _) = probe(&o)?;
    assert_eq!(actual.gpu_experts, 2269);
    assert!(!actual.kernels.prefill_loan);
    Ok(())
}
