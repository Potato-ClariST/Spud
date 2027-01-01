use super::*;
use spud_format::{AttentionSpec, FfnSpec, LayerKind, RopeSpec};
const GIB: u64 = 1 << 30;
fn geometry(layers: usize) -> ModelSpec {
    let mut m = spud_format::families::qwen4::spec(spud_format::graph::Features {
        mtp: false,
        vision: false,
    });
    m.family_id = "capacity-only".into();
    m.num_layers = layers;
    m.hidden_size = 4096;
    m.ple = None;
    m.layer_kinds = (0..layers)
        .map(|i| {
            if i % 4 == 3 {
                LayerKind::GlobalAttention
            } else {
                LayerKind::SlidingWindowAttention { window: 4096 }
            }
        })
        .collect();
    m.attention = AttentionSpec {
        query_heads: 32,
        kv_heads: 16,
        head_dim: 128,
        gated_query: false,
        rope_spec: RopeSpec {
            base: 10000,
            dimensions: 128,
        },
    };
    m
}
fn budget() -> Budget {
    Budget {
        gpu: 16 * GIB - 512 * MIB,
        host: 64 * GIB - 2048 * MIB,
        mapped: 32 * GIB - SHARED_MARGIN,
    }
}
#[test]
fn three_tiers_512_experts_fit_16_plus_64() -> Result<()> {
    let mut m = geometry(72);
    m.ffn = FfnSpec::MoE {
        num_experts: 512,
        top_k: 10,
        expert_intermediate: 2048,
        shared_expert: true,
    };
    let n = 72 * 512;
    // Keep whole triples page aligned. The global tables take the
    // remainder, so the inventory still describes exactly 50 GiB.
    let bytes = (48 * GIB / n).next_multiple_of(4096);
    let inventory = Inventory {
        embeddings: [0; 2],
        globals: 50 * GIB - bytes * n,
        layers: vec![0; 72],
        triples: vec![bytes; 72],
    };
    let limits = budget();
    let mut plan = place(&m, &inventory, 8192, limits, false)?;
    let w = plan.weights;
    assert_eq!(w.total()?, 50 * GIB);
    assert_eq!(
        (w.vram, w.mapped, w.pageable),
        (15_036_735_488, 33_821_687_808, 4_828_667_904)
    );
    assert_eq!(
        (plan.gpu_required, plan.host_required),
        (16_642_484_224, 38_784_573_440)
    );
    assert!(w.vram > 0 && w.mapped > 0 && w.pageable > 0);
    assert!(w.vram + plan.overhead.gpu <= limits.gpu && w.mapped <= limits.mapped);
    assert!(w.mapped + w.pageable + plan.overhead.host <= limits.host);
    assert_eq!(plan.overhead.routing, 72 * 512 * 2);
    assert!(!m.compact_experts());
    for e in &plan.experts {
        assert_eq!(e.tier(511)?, LayerTier::Pageable);
        assert!(e.tier(512).is_err());
        assert_eq!(e.vram_experts + e.mapped_experts + e.pageable_experts, 512);
    }
    plan.weights.mapped += 1;
    assert!(shadow::audit_model(&m, &inventory, &plan, limits).is_err());
    assert!(
        place(
            &m,
            &inventory,
            8192,
            Budget {
                host: 30 * GIB,
                ..limits
            },
            false
        )
        .is_err()
    );
    Ok(())
}
#[test]
fn dense_52_has_no_moe_ple_delta_or_index() -> Result<()> {
    let mut m = geometry(52);
    m.ffn = FfnSpec::Dense {
        intermediate: 14336,
    };
    let inv = Inventory {
        embeddings: [0; 2],
        globals: 20 * GIB - 52 * 384 * MIB,
        layers: vec![384 * MIB; 52],
        triples: vec![0; 52],
    };
    let b = budget();
    let p = place(&m, &inv, 8192, b, false)?;
    assert_eq!(p.weights.total()?, 20 * GIB);
    assert_eq!(
        (p.weights.vram, p.weights.mapped, p.weights.pageable),
        (15_435_038_720, 6_039_797_760, 0)
    );
    assert_eq!(
        p.overhead.kv,
        (39 * 4096 + 13 * 8192) * 16 * 128 * 2 * 34 / 32
    );
    assert!(p.experts.is_empty());
    assert_eq!(
        p.overhead.routing + p.overhead.index + p.overhead.recurrence + p.overhead.ple,
        0
    );
    assert!(p.layers.contains(&LayerTier::Vram) && p.layers.contains(&LayerTier::Mapped));
    let reduced = place(&m, &inv, 8192, Budget { mapped: GIB, ..b }, false)?;
    assert!(reduced.layers.contains(&LayerTier::Pageable));
    assert_eq!(reduced.weights.total()?, 20 * GIB);
    assert_eq!(
        (
            reduced.weights.vram,
            reduced.weights.mapped,
            reduced.weights.pageable
        ),
        (15_435_038_720, 805_306_368, 5_234_491_392)
    );
    assert_eq!(
        place(&m, &inv, 8192, Budget { mapped: 0, ..b }, false)?
            .weights
            .mapped,
        0
    );
    Ok(())
}
#[test]
fn shared_budget_respects_usage_and_host() -> Result<()> {
    let readings = json!({"dxgi_shared_budget":32*GIB,"dxgi_shared_used":GIB});
    assert_eq!(
        shared_limit(&readings, 60 * GIB, None, None)?,
        31 * GIB - SHARED_MARGIN
    );
    assert_eq!(shared_limit(&readings, GIB, None, None)?, GIB);
    assert_eq!(shared_limit(&Value::Null, GIB, None, None)?, 0);
    Ok(())
}

#[test]
fn dense_native_owners_match_exact_mixed_inventory() -> Result<()> {
    use anyhow::Context;
    use spud_format::families::muse::*;
    use spud_format::{
        AttentionGate, DenseRules, PositionEncoding, SpecialTokens, TransformerGraph,
        TransformerLayer,
        families::{FamilySchema, transformer::Transformer},
        layout::Encoding,
    };
    fn fixture() -> ModelSpec {
        let local = |i: usize| i % 4 != 3;
        ModelSpec {
            family_id: ID.into(),
            num_layers: 52,
            hidden_size: 6656,
            vocab_size: 202048,
            layer_kinds: (0..52)
                .map(|i| {
                    if local(i) {
                        LayerKind::SlidingWindowAttention { window: 2048 }
                    } else {
                        LayerKind::GlobalAttention
                    }
                })
                .collect(),
            attention: AttentionSpec {
                query_heads: 32,
                kv_heads: 2,
                head_dim: 128,
                gated_query: true,
                rope_spec: RopeSpec {
                    dimensions: 128,
                    base: 500000,
                },
            },
            ffn: FfnSpec::Dense {
                intermediate: 19968,
            },
            ple: None,
            mtp: None,
            vision: None,
            special_tokens: SpecialTokens {
                bos: Some(BOS),
                eos: EOS,
                start: START,
                end: EOT,
                think: None,
                tool: None,
            },
            nemochonk_rules: None,
            dense_rules: Some(DenseRules {
                context: 1048576,
                graph: TransformerGraph {
                    tied: false,
                    gelu: false,
                    embedding_scale: 1.,
                    layer_scale: false,
                    normalize_values: false,
                    layers: vec![
                        TransformerLayer {
                            heads: 32,
                            kv: 2,
                            dim: 128,
                            rotary: 128,
                            base: 500000.,
                            scale: 1. / 128f32.sqrt(),
                            frequencies: false,
                            tied_kv: false
                        };
                        52
                    ],
                },
                positions: (0..52)
                    .map(|i| {
                        if local(i) {
                            PositionEncoding::AdjacentRope
                        } else {
                            PositionEncoding::NoPe
                        }
                    })
                    .collect(),
                rms_norm_eps: 1e-5,
                post_norm_eps: 1e-8,
                norm_offset: 0.,
                normalize_embedding: true,
                qk_norm: true,
                gate: AttentionGate::SeparateSigmoid,
                logit_scale: 0.19611613,
                logit_softcap: 20.,
            }),
        }
    }

    fn encoding(name: &str) -> Result<Encoding> {
        use Encoding::*;
        let role = name
            .strip_suffix(".weight")
            .context("expected weight")?
            .rsplit('.')
            .next()
            .unwrap();
        Ok(match role {
            "attn_gate" | "ffn_gate" | "ffn_up" | "ffn_down" => IQ3_XXS,
            "attn_q" | "attn_k" => IQ2_S,
            "attn_output" | "token_embd" => IQ3_S,
            "attn_v" => Q4_K,
            "output" => Q5_K,
            "output_norm"
            | "attn_norm"
            | "ffn_norm"
            | "post_attention_norm"
            | "post_ffw_norm"
            | "attn_q_norm"
            | "attn_k_norm" => F32,
            _ => anyhow::bail!("unknown Muse tensor {name}"),
        })
    }

    let spec = fixture();
    let mut inv = Inventory {
        embeddings: [0; 2],
        globals: 0,
        layers: vec![0; 52],
        triples: vec![0; 52],
    };
    for (name, t) in Transformer.tensors(&spec)? {
        let bytes = encoding(&name)?.bytes(&t.dims)?;
        if let Some(rest) = name.strip_prefix("blk.") {
            let i = rest.split_once('.').unwrap().0.parse::<usize>()?;
            inv.layers[i] += bytes;
        } else {
            inv.globals += bytes;
        }
    }
    let budget = Budget {
        gpu: 16 * GIB,
        mapped: 4 * GIB,
        host: 60 * GIB,
    };
    for ctx in [2048u64, 8192, 32768] {
        let plan = place(&spec, &inv, ctx, budget, false)?;
        assert_eq!(plan.weights.vram, 11129267968);
        assert_eq!(plan.overhead.kv, (39 * 2048 + 13 * ctx) * 544);
        assert_eq!(plan.overhead.pending, 52 * 128 * 544);
        assert_eq!(plan.overhead.staging, 0);
        assert_eq!(plan.audit["matches"], true);
        assert!(plan.experts.is_empty());
    }
    // Without a request the tile grows while every layer stays in VRAM.
    let limits = |chunk: Option<&str>| -> Result<Limits> {
        use clap::Parser;
        let mut line = vec!["spud", "plan", "--model", "x", "--ctx", "8192"];
        line.extend(chunk.iter().flat_map(|c| ["--prefill-chunk", *c]));
        let crate::Command::Plan(o) = crate::Cli::try_parse_from(line)?.command else {
            unreachable!()
        };
        let mut limits = o.limits;
        limits.auto_tile = chunk.is_none();
        Ok(limits)
    };
    let auto = |gpu| {
        place_auto(
            &spec,
            &inv,
            &limits(None)?,
            Budget { gpu, ..budget },
            false,
            0,
        )
    };
    let need = |rows| -> Result<u64> {
        Ok(place_with_tile(&spec, &inv, 8192, budget, false, rows)?.gpu_required)
    };
    assert_eq!(auto(16 * GIB)?.1, 2048);
    let mut measured = limits(None)?;
    measured.prefill_chunk = 1024;
    measured.profile.status = "applied";
    assert_eq!(
        place_auto(&spec, &inv, &measured, budget, false, 0)?.1,
        1024
    );
    // With no room for offloading, a measured tile may shrink. A pinned
    // one has to fail instead of silently changing the requested geometry.
    let limited = Budget {
        gpu: need(1024)? - 1,
        mapped: 0,
        host: place_with_tile(&spec, &inv, 8192, budget, false, 1024)?.host_required,
    };
    assert_eq!(
        super::super::tile::resident_rows(&spec, &inv, &measured, need(768)?, 1024)?,
        Some(768)
    );
    assert_eq!(
        super::super::tile::resident_rows(&spec, &inv, &measured, need(1024)?, 1024)?,
        None
    );
    assert_eq!(
        super::super::tile::resident_rows(&spec, &inv, &measured, 0, 1024)?,
        None
    );
    measured.auto_tile = false;
    assert!(place_auto(&spec, &inv, &measured, limited, false, 0).is_err());
    measured.auto_tile = true;
    assert_eq!(
        place_auto(&spec, &inv, &measured, limited, false, 0)?.1,
        512
    );
    for (gpu, rows) in [
        (need(2048)? - 1, 1024),
        (need(1024)? - 1, 512),
        (8 * GIB, 512),
    ] {
        let (plan, chosen) = auto(gpu)?;
        assert_eq!((plan.overhead.tile, chosen), (rows as u64, rows));
        assert!(plan.gpu_required <= gpu);
    }
    // A one-byte shortfall used to require both a staging slab and
    // moving complete layers. Only move an untied embedding when pinned
    // space is available. Check with the real Muse embedding geometry.
    let mut input = 0;
    for (name, t) in Transformer.tensors(&spec)? {
        if name == "token_embd.weight" {
            input = encoding(&name)?.bytes(&t.dims)?;
        }
    }
    let full = need(1024)?;
    let tight = Budget {
        gpu: full - 1,
        ..budget
    };
    let untied = Inventory {
        embeddings: [input, 0],
        globals: inv.globals,
        layers: inv.layers.clone(),
        triples: inv.triples.clone(),
    };
    let mapped = place_with_tile(&spec, &untied, 8192, tight, false, 1024)?;
    assert!(input > 0 && mapped.mapped_embeddings);
    assert_eq!(mapped.weights.mapped, input);
    assert_eq!(mapped.overhead.staging, 0);
    assert_eq!(mapped.gpu_required + input, full);
    assert!(mapped.layers.iter().all(|t| *t == LayerTier::Vram));
    assert_eq!(mapped.audit["matches"], true);
    assert!(!place_with_tile(&spec, &untied, 8192, budget, false, 1024)?.mapped_embeddings);
    assert!(
        !place_with_tile(
            &spec,
            &untied,
            8192,
            Budget { mapped: 0, ..tight },
            false,
            1024
        )?
        .mapped_embeddings
    );
    let mut tied = spec.clone();
    tied.dense_rules.as_mut().unwrap().graph.tied = true;
    assert!(!place_with_tile(&tied, &untied, 8192, tight, false, 1024)?.mapped_embeddings);
    let (plan, chosen) = place_auto(&spec, &inv, &limits(Some("256"))?, budget, false, 0)?;
    assert_eq!((plan.overhead.tile, chosen), (256, 256));
    let defaults = |spec: &ModelSpec, flags: &[&str]| -> Result<(bool, u64)> {
        use clap::{CommandFactory, FromArgMatches};
        let line = ["spud", "plan", "--model", "x", "--ctx", "8192"];
        let line = line.iter().chain(flags);
        let matches = crate::Cli::command().try_get_matches_from(line)?;
        let crate::Command::Plan(o) = crate::Cli::from_arg_matches(&matches)?.command else {
            unreachable!()
        };
        let mut limits = o.limits;
        limits.family_defaults(spec, matches.subcommand().unwrap().1);
        Ok((limits.auto_tile, limits.prefill_chunk))
    };
    let qwen4 = geometry(4);
    for (spec, flags, expected) in [
        (&spec, &[][..], (true, 512)),
        (&spec, &["--q8-prompt"], (true, 512)),
        (&spec, &["--prefill-chunk", "512"], (false, 512)),
        (&qwen4, &[], (false, 512)),
    ] {
        assert_eq!(defaults(spec, flags)?, expected, "{flags:?}");
    }
    // A plan with room for the Q8_1 operand of 512 rows but not for the FP16
    // one takes a shorter tile.
    let tight = Budget {
        gpu: 10865 * MIB,
        mapped: 0,
        host: 256 * MIB,
    };
    assert!(place_with_tile(&spec, &inv, 8192, tight, false, 512).is_err());
    let (plan, chosen) = place_auto(&spec, &inv, &limits(None)?, tight, false, 0)?;
    assert_eq!((plan.overhead.tile, chosen), (256, 256));
    assert_eq!(plan.weights.pageable, 0);
    let mut q8 = limits(None)?;
    q8.kernels.q8_prompt = true;
    assert_eq!(place_auto(&spec, &inv, &q8, tight, false, 0)?.1, 512);
    assert_eq!(place_auto(&spec, &inv, &q8, budget, false, 0)?.1, 512);
    // The earlier kernels keep their longest tile and their operand buffers.
    for (chunk, rows) in [("512", 512), ("1024", 1024), ("2048", 1024), ("8192", 1024)] {
        let mut limits = limits(Some(chunk))?;
        limits.kernels.q8_prompt = true;
        let (plan, chosen) = place_auto(&spec, &inv, &limits, budget, false, 0)?;
        assert_eq!((plan.overhead.tile, chosen), (rows as u64, rows));
        assert!(!plan.overhead.half);
        if rows == 512 {
            assert_eq!(plan.overhead.scratch, 145871328 + 512 * 128 * 4);
        }
    }
    let capped = Budget {
        gpu: 8 * GIB,
        mapped: GIB,
        ..budget
    };
    let plan = place(&spec, &inv, 32768, capped, false)?;
    assert_eq!(plan.overhead.staging, 185131008);
    // Share attention scratch with the larger FP16 operand of the FFN. One
    // table holds the rotary angles of all layers.
    let operand = 3 * 128 * 32 * 130 * 4; // three speculative rows
    let angles = 128 * 128 * 4;
    let attention = 128 * 32 * 130 * 4;
    assert_eq!(
        plan.gpu_required,
        8481947136 + operand - attention + 52 * 24 + angles
    );
    assert_eq!(plan.host_required, 3431740672);
    assert_eq!(plan.weights.mapped, 925655040);
    assert_eq!(plan.weights.pageable, 2221572096);
    assert!(
        place(
            &spec,
            &inv,
            32768,
            Budget {
                host: 2 * GIB,
                ..capped
            },
            false
        )
        .is_err()
    );
    Ok(())
}
