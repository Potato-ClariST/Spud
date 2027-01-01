use super::*;
use spud_format::{
    AttentionSpec, FfnSpec, LayerKind, RopeSpec, SpecialTokens,
    families::nemochonk::{NemoChonkFfn, NemoChonkLayer, NemoChonkRules},
};

fn make_spec(dense_w: usize, moe_w: usize) -> ModelSpec {
    ModelSpec {
        family_id: "nemochonk".into(),
        num_layers: 2,
        hidden_size: 3072,
        vocab_size: 262144,
        layer_kinds: vec![LayerKind::DeltaNet, LayerKind::SparseAttention],
        attention: AttentionSpec {
            query_heads: 16,
            kv_heads: 1,
            head_dim: 256,
            gated_query: false,
            rope_spec: RopeSpec {
                dimensions: 0,
                base: 10000,
            },
        },
        ffn: FfnSpec::MoE {
            num_experts: 512,
            top_k: 10,
            expert_intermediate: moe_w,
            shared_expert: true,
        },
        ple: None,
        mtp: None,
        vision: None,
        dense_rules: None,
        special_tokens: SpecialTokens {
            bos: Some(1),
            eos: 2,
            start: 3,
            end: 4,
            think: Some([34, 35]),
            tool: Some([9, 32]),
        },
        nemochonk_rules: Some(NemoChonkRules {
            context: 8192,
            rms_norm_eps: 1e-5,
            layer_norm_eps: 1e-6,
            hc_streams: 3,
            relu_tanh_clamp: 16.0,
            ssm_heads: 24,
            ssm_d_k: 128,
            ssm_d_v: 64,
            ssm_conv_k: 4,
            ssm_householder: 3,
            ssm_decay_min: 0.0,
            indexer_heads: 4,
            indexer_dim: 128,
            indexer_top_k: 2048,
            moe_latent_size: 768,
            expert_weights_scale: 3.16,
            expert_weights_norm: true,
            router_bias_on_logits: false,
            separate_mtp_vocab: false,
            layers: vec![
                NemoChonkLayer {
                    is_gdp: true,
                    ffn: NemoChonkFfn::Dense {
                        intermediate: dense_w,
                    },
                },
                NemoChonkLayer {
                    is_gdp: false,
                    ffn: NemoChonkFfn::MoE {
                        intermediate: moe_w,
                    },
                },
            ],
        }),
    }
}

/// A tile of the earlier kernels.
fn q8(rows: usize) -> tiers::Tile {
    tiers::Tile {
        rows,
        half: false,
        verify: false,
    }
}

#[test]
fn moe_inter_uses_expert_width_not_dense_width() -> Result<()> {
    let b_wide = Buffers::new(&make_spec(12288, 4096), 8192, 512)?;
    let b_same = Buffers::new(&make_spec(4096, 4096), 8192, 512)?;
    assert_eq!(b_wide.moe_inter, 512 * 10 * 4096 * 2);
    assert_eq!(b_wide.moe_inter, b_same.moe_inter);
    // Long tiles share a bounded buffer. Other expert shapes cannot take them.
    let long = Buffers::new(&make_spec(12288, 4096), 8192, 8192)?;
    assert_eq!(long.moe_inter, HIDDEN * 4096 * 2);
    assert_eq!(long.moe_slots, (512 + 320) * 24 + 81920 * 4);
    assert!(Buffers::new(&make_spec(12288, 8192), 8192, 8192).is_err());
    assert!(Buffers::new(&make_spec(12288, 8192), 8192, 2048).is_ok());
    // The earlier kernels keep their exact buffers and their longest tile.
    let old = Buffers::new(&make_spec(12288, 4096), 8192, q8(2048))?;
    assert_eq!(old.moe_inter, 2048 * 10 * 128 * 36);
    assert_eq!(old.moe_slots, 512 * 24 + 20480 * 4);
    assert_eq!(old.pack_work, (2048 + 64) * (12288 / 32) * 36);
    assert!(Buffers::new(&make_spec(12288, 4096), 8192, q8(4096)).is_err());
    assert_eq!(b_wide.shared_up, 512 * 12288 * 4);
    assert_eq!(b_same.shared_up, 512 * 4096 * 4);
    Ok(())
}

/// The 40-layer UD-Q4_K_XL inventory, with no model file or GPU needed.
fn full_model() -> (ModelSpec, tiers::Inventory) {
    let mut s = make_spec(12288, 4096);
    s.num_layers = 40;
    s.layer_kinds.clear();
    let r = s.nemochonk_rules.as_mut().unwrap();
    r.context = 1048576;
    r.layers.clear();
    let mut inv = tiers::Inventory {
        embeddings: [0; 2],
        globals: 1_711_288_332,
        layers: vec![],
        triples: vec![],
    };
    for i in 0..40 {
        let is_gdp = !matches!(i, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36);
        let (ffn, extra, pair) = match i {
            0 | 1 | 38 | 39 => (
                NemoChonkFfn::Dense {
                    intermediate: 12288,
                },
                80_228_412,
                0,
            ),
            2 | 6 | 11 | 16 | 21 | 26 | 31 | 35 => (NemoChonkFfn::None, 0, 0),
            _ => (NemoChonkFfn::MoE { intermediate: 4096 }, 38_073_416, PAIR),
        };
        s.layer_kinds.push(if is_gdp {
            LayerKind::DeltaNet
        } else {
            LayerKind::SparseAttention
        });
        r.layers.push(NemoChonkLayer { is_gdp, ffn });
        let mixer = if is_gdp { 65_777_916 } else { 30_585_916 };
        inv.layers.push(mixer + extra);
        inv.triples.push(pair);
    }
    (s, inv)
}
const PAIR: u64 = 3_342_336;

#[test]
fn dedicated_companion_tables_are_part_of_the_nano_graph() -> Result<()> {
    use spud_format::families::{
        FamilySchema,
        nemochonk::{NemoChonk, NemoChonkLayer},
    };
    let (mut s, _) = full_model();
    s.nemochonk_rules.as_mut().unwrap().separate_mtp_vocab = true;
    assert!(s.validate().is_err());
    s.num_layers += 1;
    s.layer_kinds.push(LayerKind::SparseAttention);
    s.nemochonk_rules
        .as_mut()
        .unwrap()
        .layers
        .push(NemoChonkLayer {
            is_gdp: false,
            ffn: NemoChonkFfn::MoE { intermediate: 4096 },
        });
    s.mtp = Some(spud_format::MtpSpec { layers: 1 });
    let separate = NemoChonk.tensors(&s)?;
    s.nemochonk_rules.as_mut().unwrap().separate_mtp_vocab = false;
    let shared = NemoChonk.tensors(&s)?;
    assert_eq!(separate.len(), shared.len() + 2);
    for key in ["token_embd.weight", "output.weight"] {
        let name = format!("blk.40.nextn.{key}");
        assert!(!shared.contains_key(&name));
        assert_eq!(separate[&name].dims, shared[key].dims);
        assert_eq!(separate[&name].role, spud_format::graph::Role::Decoder);
    }
    Ok(())
}

/// Place the full model with 2,048-row Q8_1 tiles and nothing mapped.
fn place(ctx: u64, gpu: u64, host: u64, cache: usize) -> Result<tiers::ModelPlan> {
    let (s, inv) = full_model();
    let limits = tiers::Budget {
        gpu,
        mapped: 0,
        host: host * MIB,
    };
    tiers::place_with_cache(&s, &inv, ctx, limits, false, q8(2048), cache)
}

fn dense_in_vram(p: &tiers::ModelPlan) -> bool {
    use tiers::LayerTier::Vram;
    p.globals == Vram && p.layers.iter().all(|&t| t == Vram)
}

/// Follow one budget cut from the live reading to the replacement plan.
/// Memory values are in MiB.
#[test]
fn pr45_budget_boundaries() -> Result<()> {
    #[derive(Debug, PartialEq)]
    enum Outcome {
        Continue,
        /// Experts in VRAM before and after.
        Reload(usize, usize),
        Stop,
    }
    use Outcome::*;
    // Context and budget when planning, then usage before the globals load.
    let long = (1048576, 14720, 7710);
    let short = (8192, 15419, 1106);
    #[rustfmt::skip]
    let cases = [
        // Case, start, budget after the cut, host limit, cache percentage.
        ("no cut", short, 15419, 38600, 0, Continue),
        ("dense weights no longer fit", long, 9000, 57344, 0, Stop),
        ("one expert restores the reserve", long, 13442, 55296, 0, Reload(8, 7)),
        ("the reserve is out of reach", long, 13000, 55296, 0, Continue),
        ("all experts cover the deficit", long, 12920, 55296, 0, Reload(8, 0)),
        ("all experts are not enough", long, 12900, 55296, 0, Stop),
        ("host RAM for exactly the reserve", short, 14043, 38600, 0, Reload(2272, 2268)),
        ("no host RAM for the reserve", short, 14043, 38550, 0, Continue),
        ("host RAM for part of the reserve", short, 13500, 38600, 0, Reload(2272, 2257)),
        ("host RAM for exactly one expert", short, 13542, 38553, 0, Reload(2272, 2271)),
        ("host RAM below the deficit", short, 13480, 38600, 0, Stop),
        ("moved experts already have a copy", short, 13206, 46000, 100, Reload(2272, 2005)),
        ("half of the moved experts have a copy", short, 13206, 42600, 50, Reload(2272, 2005)),
    ];
    for (case, (ctx, initial, used), budget, host, cache, expected) in cases {
        let plan = |gpu| place(ctx, gpu, host, cache);
        let p = plan(initial * MIB - policy::load_margin(initial * MIB) - 150 * MIB)?;
        // The workspace except the expert pointer tables is already allocated.
        let room = (budget - used) * MIB + p.overhead.gpu - p.overhead.routing;
        let outcome = match after_cut(&p, room, false, plan) {
            Ok(None) => {
                assert!(p.gpu_required <= room, "{case}");
                Continue
            }
            Ok(Some(q)) => {
                assert!(dense_in_vram(&q), "{case}");
                assert!(q.gpu_required <= room, "{case}");
                assert!(q.host_required <= host * MIB, "{case}");
                // The replacement stays while the budget holds it.
                let next = after_cut(&q, q.gpu_required, true, plan)?;
                assert!(next.is_none(), "{case}");
                Reload(p.vram_experts(), q.vram_experts())
            }
            Err(_) => {
                assert!(p.gpu_required > room, "{case}");
                Stop
            }
        };
        assert_eq!(outcome, expected, "{case}");
    }
    Ok(())
}

#[test]
fn a_fixed_size_changes_only_on_a_deficit() -> Result<()> {
    let plan = |gpu| place(8192, gpu, 61440, 0);
    let p = plan(12800 * MIB)?;
    let room = p.gpu_required + 100 * MIB;
    assert!(after_cut(&p, room, true, plan)?.is_none());
    let q = after_cut(&p, room, false, plan)?.unwrap();
    assert!(q.gpu_required + policy::GpuPressure::MIN_FREE <= room);
    let q = after_cut(&p, p.gpu_required - 1, true, plan)?.unwrap();
    assert!(q.gpu_required + policy::GpuPressure::MIN_FREE < p.gpu_required);
    assert_eq!(q.weights.total()?, p.weights.total()?);
    Ok(())
}

#[test]
fn dense_weights_never_leave_vram() -> Result<()> {
    let plan = |gpu| place(8192, gpu, 61440, 0);
    let p = plan(13340 * MIB)?;
    let dense = p.gpu_required - p.vram_experts() as u64 * PAIR;
    let bare = plan(dense)?;
    assert_eq!(bare.vram_experts(), 0);
    assert!(dense_in_vram(&bare));
    let e = plan(dense - 1).unwrap_err().to_string();
    assert!(
        e.starts_with("insufficient VRAM for non-expert weights"),
        "{e}"
    );
    Ok(())
}

/// The limits of a command line, with the defaults of NemoChonk.
fn limits(spec: &ModelSpec, flags: &[&str]) -> Result<Limits> {
    use clap::{CommandFactory, FromArgMatches};
    let line = ["spud", "plan", "--model", "x", "--ctx", "8192"];
    let matches = crate::Cli::command().try_get_matches_from(line.iter().chain(flags))?;
    let crate::Command::Plan(o) = crate::Cli::from_arg_matches(&matches)?.command else {
        unreachable!()
    };
    let mut limits = o.limits;
    limits.family_defaults(spec, matches.subcommand().unwrap().1);
    Ok(limits)
}

/// An automatic tile has no experts to give back when it fills the budget with
/// its workspace, so it has to shrink itself. A requested one stays.
#[test]
fn a_budget_cut_shortens_an_automatic_tile() -> Result<()> {
    let (s, inv) = full_model();
    for (flags, expected) in [(&[][..], Some(4096)), (&["--prefill-chunk", "8192"], None)] {
        let limits = limits(&s, flags)?;
        let place = |gpu| {
            let budget = tiers::Budget {
                gpu,
                mapped: 0,
                host: 61440 * MIB,
            };
            Ok(tiers::place_auto(&s, &inv, &limits, budget, false, 0)?.0)
        };
        let p = place(8300 * MIB)?;
        assert_eq!((p.overhead.tile, p.vram_experts()), (8192, 0));
        // 100 MiB of other usage below a budget of 8,000 MiB.
        let room = 7900 * MIB;
        match (after_cut(&p, room, false, place), expected) {
            (Ok(Some(q)), Some(rows)) => {
                assert_eq!(q.overhead.tile, rows);
                assert!(q.gpu_required + policy::GpuPressure::MIN_FREE <= room);
                assert!(dense_in_vram(&q));
            }
            (Err(_), None) => {}
            (other, _) => panic!("{flags:?}: {other:?}"),
        }
    }
    Ok(())
}

/// If no automatic tile fits, the error names what the shortest one needs.
#[test]
fn a_failed_automatic_tile_reports_the_least_memory() -> Result<()> {
    let (s, inv) = full_model();
    for (flags, needed) in [(&[][..], 12030), (&["--prefill-chunk", "2048"], 12762)] {
        let mut limits = limits(&s, flags)?;
        limits.ctx = 1_048_576;
        let attempt = |gpu: u64| {
            let budget = tiers::Budget {
                gpu: gpu * MIB,
                mapped: 0,
                host: 61440 * MIB,
            };
            tiers::place_auto(&s, &inv, &limits, budget, false, 0)
        };
        attempt(needed)?;
        let error = attempt(needed - 1).unwrap_err().to_string();
        let expected = format!("{needed} MiB needed, {} MiB available", needed - 1);
        assert!(error.ends_with(&expected), "{error}");
    }
    Ok(())
}

/// Without a request the longest tile wins whose plan the loader accepts.
#[test]
fn automatic_tiles_leave_room_for_the_dense_weights() -> Result<()> {
    use tiers::{Budget, LayerTier, place_auto};
    let (s, inv) = full_model();
    // The dense weights and workspace of 8,192 rows take 8,702,805,252 bytes.
    // A plain step records one ID and 40 x 10 routes beside the DSA flag.
    for (gpu, flags, rows) in [
        (8_702_805_252, &[][..], 8192),
        (8_702_805_251, &[], 4096),
        (7_205_598_724, &[], 4096),
        (7_205_598_723, &[], 2048),
        // Shorter tiles only where the usual one cannot fit.
        (6_456_995_460, &[], 2048),
        (6_456_995_459, &[], 1024),
        (6_032_362_180, &[], 1024),
        (6_032_362_179, &[], 512),
        // 512 rows fit here with the earlier operands only.
        (5520 * MIB, &[], 256),
        (5520 * MIB, &["--q8-prompt"], 512),
        (6_394_636_036, &["--q8-prompt"], 2048),
        (6_394_636_035, &["--q8-prompt"], 1024),
        (5800 * MIB, &["--q8-prompt"], 1024),
        (13340 * MIB, &[], 8192),
        (13340 * MIB, &["--q8-prompt"], 2048),
        (13340 * MIB, &["--prefill-chunk", "2048"], 2048),
        (
            13340 * MIB,
            &["--prefill-chunk", "8192", "--q8-prompt"],
            2048,
        ),
    ] {
        let host = 61440 * MIB;
        let budget = Budget {
            gpu,
            mapped: 0,
            host,
        };
        let limits = limits(&s, flags)?;
        let (plan, chosen) = place_auto(&s, &inv, &limits, budget, false, 0)?;
        assert_eq!(
            (plan.overhead.tile, chosen),
            (rows as u64, rows),
            "{gpu} {flags:?}"
        );
        assert_eq!(plan.overhead.half, !limits.kernels.q8_prompt);
        assert_eq!(plan.globals, LayerTier::Vram);
        assert!(plan.layers.iter().all(|&t| t == LayerTier::Vram));
    }
    Ok(())
}

/// With a cache, a smaller plan can need less host RAM. The layers that lose
/// their last slot also free its metadata. Here 33 experts do not fit, 30 do.
#[test]
fn a_deficit_searches_every_cached_plan_for_the_full_reserve() -> Result<()> {
    let plan = |gpu| place(917504, gpu, 51256, 90);
    let first = |budget: u64| {
        let budget = budget * MIB;
        plan(budget - policy::load_margin(budget) - 150 * MIB)
    };
    let p = first(15419)?;
    assert_eq!(p.vram_experts(), 461);
    // The second cut needs 1,118 MiB free, and partial reserves would fit too.
    for budget in [12700, 13300] {
        let room = (budget - 6878) * MIB + p.overhead.gpu - p.overhead.routing;
        assert!(plan(room - 512 * MIB).is_err());
        let q = after_cut(&p, room, false, plan)?.unwrap();
        // Two cached layers each retain a u16 frequency for all 512 IDs.
        assert_eq!(q.cache_slots.iter().filter(|&&n| n != 0).count(), 2);
        assert_eq!((q.vram_experts(), q.host_required), (30, 53_745_790_536));
    }
    // A plan that still fits tries one replacement and stays.
    let p = first(15000)?;
    let room = (13300 - 6878) * MIB + p.overhead.gpu - p.overhead.routing;
    let tries = std::cell::Cell::new(0);
    let q = after_cut(&p, room, false, |gpu| {
        tries.set(tries.get() + 1);
        plan(gpu)
    })?;
    assert!(q.is_none() && tries.get() == 1);
    Ok(())
}

/// Every input of a replan comes from the time of the cut. The first reading
/// has 15,419 MiB of VRAM budget and 42,048 MiB of free RAM.
#[cfg(feature = "hip")]
#[test]
fn a_replan_uses_the_memory_available_now() -> Result<()> {
    let (spec, inventory) = full_model();
    let initial = 15419 * MIB;
    let limits = limits(&spec, &["--prefill-chunk", "2048", "--q8-prompt"])?;
    let mut planner = Planner {
        spec: &spec,
        inventory,
        ctx: 8192,
        percent: 0,
        limits: Some(&limits),
        readings: json!({"host_free": 42048 * MIB, "host_total": 65536 * MIB,
            "dxgi_shared_budget": 48305 * MIB, "dxgi_shared_used": 5 * MIB}),
        gpu: initial - policy::load_margin(initial) - 150 * MIB,
        mapped: true,
    };
    let p = planner.first()?;
    assert_eq!(p.vram_experts(), 2272);
    let mapped = |p: &tiers::ModelPlan| p.weights.mapped.div_ceil(MIB);
    // Half of physical RAM, less our usage and 512 MiB, in whole experts.
    assert_eq!(
        mapped(&p),
        (32768 * MIB - 517 * MIB) / PAIR * PAIR / MIB + 1
    );
    let workspace = p.overhead.gpu - p.overhead.routing;
    let replan = |planner: &Planner, p: &_, budget: u64, free: u64, shared: u64| {
        after_cut(p, (budget - 1106) * MIB + workspace, false, |gpu| {
            planner.place(planner.budget(gpu, free * MIB, shared * MIB)?)
        })
    };
    // Nothing else changed: 143 experts restore the reserve.
    let q = replan(&planner, &p, 13600, 42048, 48305)?.unwrap();
    assert_eq!((q.vram_experts(), mapped(&q)), (2129, mapped(&p)));
    // Other programs took 1,200 MiB of RAM: keep the plan that still fits.
    assert!(replan(&planner, &p, 13600, 40848, 48305)?.is_none());
    // On a deficit give up part of the reserve, or stop.
    let q = replan(&planner, &p, 13500, 40848, 48305)?.unwrap();
    assert!(q.host_required <= 38800 * MIB);
    assert!(replan(&planner, &p, 13500, 40600, 48305).is_err());
    // RAM freed since the first reading counts as well.
    assert!(replan(&planner, &p, 11000, 42048, 48305).is_err());
    assert!(replan(&planner, &p, 11000, 45000, 48305)?.is_some());
    // The non-local budget was cut too.
    let q = replan(&planner, &p, 13600, 42048, 20000)?.unwrap();
    assert!(mapped(&q) <= 20000 - 512 - 5);
    // Pinning failed: the same plan without mapped experts, from now on.
    let r = planner.unmap(&p)?;
    assert_eq!(
        (r.gpu_required, r.host_required),
        (p.gpu_required, p.host_required)
    );
    assert_eq!((r.vram_experts(), r.weights.mapped), (2272, 0));
    let q = replan(&planner, &r, 13600, 42048, 48305)?.unwrap();
    assert_eq!((q.vram_experts(), q.weights.mapped), (2129, 0));
    Ok(())
}

#[test]
fn pinned_embedding_shadows_and_lookup_are_charged_once() -> Result<()> {
    let (s, mut inv) = full_model();
    inv.embeddings[0] = 1536 * MIB;
    for (i, b) in inv.triples.iter_mut().enumerate() {
        if *b != 0 && i % 2 == 0 {
            *b = 2 * MIB
        }
    }
    let budget = tiers::Budget {
        gpu: 12800 * MIB,
        host: 61440 * MIB,
        mapped: 50000 * MIB,
    };
    let mut l = limits(&s, &["--prefill-chunk", "4096"])?;
    l.ctx = 16384;
    let estimate =
        |l: &Limits, b, p| -> Result<_> { Ok(tiers::place_auto(&s, &inv, l, b, false, p)?.0) };
    let base = estimate(&l, budget, 0)?;
    let cache = estimate(&l, budget, 50)?;
    assert!(cache.mapped_embeddings && cache.mapped_shadows && cache.shadow_bytes > 0);
    assert_eq!(cache.weights.pageable, 0);
    assert_eq!(base.gpu_required, cache.gpu_required);
    assert_eq!(base.host_required + cache.shadow_bytes, cache.host_required);
    let fallback = estimate(
        &l,
        tiers::Budget {
            mapped: 0,
            ..budget
        },
        0,
    )?;
    assert!(!fallback.mapped_embeddings && !fallback.mapped_shadows);
    assert!(cache.vram_experts() > fallback.vram_experts());
    l.ngram = true;
    let lookup = estimate(&l, budget, 50)?;
    // Extra GPU versions change how many weights and shadows are mapped.
    // Count the two additional host telemetry rows separately from the index.
    let private = |p: &tiers::ModelPlan| {
        p.host_required - p.weights.mapped - p.weights.pageable - p.shadow_bytes
    };
    assert_eq!(lookup.lookup_bytes, crate::plan::NGRAM_BYTES + 4 * l.ctx);
    assert_eq!(
        private(&lookup) - private(&cache),
        lookup.lookup_bytes + 2 * 4 * (1 + s.top_k() * s.num_layers) as u64
    );
    assert_eq!(lookup.overhead.recurrence, cache.overhead.recurrence * 2);
    assert_eq!(lookup.audit["matches"], true);
    Ok(())
}

#[test]
fn verification_buffers_follow_the_active_draft() -> Result<()> {
    let spec = make_spec(4096, 4096);
    let tile = tiers::Tile::from(256);
    let plain = Buffers::new(&spec, 8192, tile)?;
    let draft = Buffers::new(
        &spec,
        8192,
        tiers::Tile {
            verify: true,
            ..tile
        },
    )?;
    assert_eq!(plain.logits, spec.vocab_size * 4);
    assert_eq!(draft.logits, 3 * plain.logits);
    assert_eq!(draft.topk_err, 4 + 3 * (plain.topk_err - 4));
    assert_eq!(draft.hidden, 0);
    assert_eq!(versions(&spec, false), 1);
    assert_eq!(versions(&spec, true), 3);
    Ok(())
}
