use super::*;
use spud_format::layout::{Encoding as WeightEncoding, Layout};

const CTX: u64 = 2053;
const TRIPLE: u64 = balance::TRIPLE as u64;

fn tensors(mixed: bool) -> Vec<Tensor> {
    let tensor = |name: &str, role, stored_bytes| Tensor {
        name: name.into(),
        role,
        stored_bytes,
        dims: vec![],
        encoding: WeightEncoding::Q4_K,
        layout: Layout::BlockLe,
        offset: 0,
        source: 0,
        sha256: String::new(),
    };
    let mut tensors = vec![
        tensor("output.weight", Role::Decoder, 123),
        tensor("blk.3.attn_k.weight", Role::Decoder, 456),
        tensor("blk.40.attn_k.weight", Role::Mtp, 789),
        tensor("per_layer_token_embd.weight", Role::Ple, 20_000 * MIB),
        tensor("v.patch_embd.weight", Role::Vision, MIB),
    ];
    for layer in 0..LAYERS {
        let bytes = TRIPLE + if mixed && layer % 2 == 1 { 32 } else { 0 };
        tensors.push(tensor(
            &format!("blk.{layer}.experts"),
            Role::Expert,
            bytes * EXPERTS,
        ));
    }
    tensors
}

fn place(weights: &Weights, kv_v: KvValue, balanced: bool) -> Placement {
    let planner = Planner {
        kernels: Kernels {
            kv_v,
            rdna4: true,
            fused_decode: true,
            device_routing: true,
            stream_experts: true,
            ..Default::default()
        },
        cpu_activations: CpuActivations::Q8K,
        weights,
        budget: &Budgets {
            readings: Value::Null,
            gpu_cap: u64::MAX,
            gpu_available: u64::MAX,
            host_headroom: 0,
            host_available: u64::MAX,
        },
        chunk: 512,
        threads: 1,
        fixed: Some(41),
    };
    let p = planner.place(CTX);
    if balanced {
        planner.balanced(CTX, CTX, false, p)
    } else {
        p
    }
}

#[test]
fn cold_workspaces_have_no_additional_device_owners() -> Result<()> {
    let tensors = tensors(true);
    let weights = Weights::from_tensors(&tensors)?;
    let mut planner = Planner {
        kernels: Kernels {
            gpu_prompt_groups: true,
            packed_kv: true,
            ..place(&weights, KvValue::Q8, false).kernels
        },
        cpu_activations: CpuActivations::Q8K,
        weights: &weights,
        budget: &Budgets {
            readings: Value::Null,
            gpu_cap: u64::MAX,
            gpu_available: u64::MAX,
            host_headroom: 2048 * MIB,
            host_available: u64::MAX,
        },
        chunk: 4608,
        threads: 8,
        fixed: Some(41),
    };
    let ctx = 262144;
    let base = planner.place(ctx);
    planner.kernels.prefill_loan = true;
    let packed = planner.place(ctx);
    assert_eq!(base.gpu_required, packed.gpu_required);
    assert_eq!(
        packed.host_required - base.host_required,
        (8192 - 4608) * (16384 + 1024)
    );
    assert_eq!(audit(&tensors, ctx, &weights, &packed)?["matches"], true);
    Ok(())
}

#[test]
fn mixed_experts_mirrors_and_q8_draft_across_target_formats() -> Result<()> {
    let tensors = tensors(true);
    let mut weights = Weights::from_tensors(&tensors)?;
    // The 123-byte output and 456-byte layer each own their trailing slab
    // padding. The separately loaded MTP tensor keeps its file byte count.
    assert_eq!(weights.decoder, 256 + 512);
    assert_eq!(weights.inactive_mtp, 789);
    weights.active_mtp = std::mem::take(&mut weights.inactive_mtp);
    for (fmt, key, value) in [
        (KvValue::Q8, 544, 544),
        (KvValue::Q4, 544, 288),
        (KvValue::Nvfp4, 288, 288),
    ] {
        weights.wide_draft = fmt == KvValue::Nvfp4;
        let mut p = place(&weights, fmt, false);
        p.mirror_from = Some(39);
        p.host_required += p.gpu_expert_bytes - weights.prefix[39];
        let a = audit(&tensors, CTX, &weights, &p)?;
        assert_eq!(a["matches"], true, "{}", a["deltas"]);
        assert_eq!(a["global_decoder"], 256);
        let l = &a["layers"];
        assert_eq!(l[0]["gpu_expert_bytes"], 2 * TRIPLE);
        assert_eq!(l[0]["host_expert_bytes"], 254 * TRIPLE);
        assert_eq!(l[0]["host_mirror_bytes"], TRIPLE);
        assert_eq!(l[39]["host_mirror_bytes"], TRIPLE + 32);
        assert_eq!(l[1]["ple_convolution"], 9 * 8192 * 4);
        assert_eq!(l[3]["decoder"], 512);
        assert_eq!(l[3]["key"], key * CTX);
        assert_eq!(l[3]["value"], value * CTX);
        assert_eq!(l[3]["index_completed"], CTX / 4 * 512);
        assert_eq!(l[3]["index_pending"], 512);
        assert_eq!(
            l[3]["verify_states"],
            if weights.wide_draft { 6 } else { 3 } * 512
        );
        assert_eq!(a["mtp"]["q8_cache"]["value"], 544 * CTX);
    }
    Ok(())
}

#[test]
fn dedicated_replicas_and_lookup_only_verification() -> Result<()> {
    let tensors = tensors(false);
    let mut weights = Weights::from_tensors(&tensors)?;
    for lookup in [false, true] {
        weights.ngram = lookup;
        let mut p = place(&weights, KvValue::Q4, true);
        p.reserve_dedicated(2)?;
        let a = audit(&tensors, CTX, &weights, &p)?;
        assert_eq!(a["matches"], true, "{}", a["deltas"]);
        assert_eq!(a["verify_versions"], if lookup { 3 } else { 0 });
        assert_eq!(a["totals"]["dedicated_bytes"], 2 * TRIPLE);
        assert_eq!(
            a["shared"]["balanced_scratch_slots"],
            p.balance.unwrap().scratch_slots
        );
        assert_eq!(a["shared"]["workspace"]["mtp_tail"]["bytes"], 0);
        assert_eq!(a["totals"]["mtp_cache"], 0);
        assert_eq!(a["totals"]["inactive_mtp"], 789);
        assert!(p.reserve.expert_staging > 0);
    }
    Ok(())
}

#[test]
#[cfg(feature = "hip")]
fn post_load_ple_extension_has_one_owner() -> Result<()> {
    let tensors = tensors(false);
    let w = Weights::from_tensors(&tensors)?;
    let mut p = place(&w, KvValue::Q8, false);
    let before = (
        p.host_required,
        p.reserve.ple_cache_and_staging,
        p.gpu_required,
    );
    let bytes = 21_845_823_488;
    assert!(p.charge_ple_cache(bytes - 1, bytes).is_err());
    assert_eq!(p.charge_ple_cache(bytes + 123, bytes)?, 123);
    assert_eq!(
        (
            p.host_required,
            p.reserve.ple_cache_and_staging,
            p.gpu_required
        ),
        (before.0 + bytes, before.1 + bytes, before.2)
    );
    let a = audit(&tensors, CTX, &w, &p)?;
    assert_eq!(a["matches"], true, "{}", a["deltas"]);
    Ok(())
}
#[test]
fn resource_totals_charge_rings_once_and_never_charge_loans() -> Result<()> {
    let tensors = tensors(false);
    let w = Weights::from_tensors(&tensors)?;
    let mut p = place(&w, KvValue::Q8, true);
    p.reserve_dedicated(3)?;
    let a = audit(&tensors, CTX, &w, &p)?;
    let resources = &a["shared"]["resources"];
    assert_eq!(resources["events_observed"], false);
    assert_eq!(resources["balanced_loans"]["extra_bytes"], 0);
    assert_eq!(resources["gpu"]["dedicated"], 3 * TRIPLE);
    assert_eq!(resources["gpu"]["scratch"], p.reserve.gpu_scratch);
    assert_eq!(resources["host"]["pinned_staging"], p.reserve.host_staging);
    assert_eq!(
        resources["host"]["mapped_experts"],
        w.experts - p.gpu_expert_bytes
    );
    for (side, expected) in [("gpu", p.gpu_required), ("host", p.host_required)] {
        let items = resources[side].as_object().unwrap();
        assert_eq!(sum(items.values().map(|v| v.as_u64().unwrap()))?, expected);
    }
    let split = p.balance.as_mut().unwrap();
    split.kv_slots += 1;
    split.index_slots += 1;
    let bad = audit(&tensors, CTX, &w, &p)?;
    assert_eq!(bad["matches"], false);
    assert_eq!(bad["deltas"]["balanced_kv_capacity"], -(TRIPLE as i64));
    assert_eq!(bad["deltas"]["balanced_index_capacity"], -(TRIPLE as i64));
    assert_eq!(bad["deltas"]["gpu_required"], 0);
    p.reserve.host_scratch = p.reserve.host_staging;
    assert!(audit(&tensors, CTX, &w, &p).is_err());
    Ok(())
}

#[test]
fn detects_offsetting_field_errors_even_when_totals_match() -> Result<()> {
    let tensors = tensors(false);
    let weights = Weights::from_tensors(&tensors)?;
    let mut p = place(&weights, KvValue::Q4, false);
    p.reserve.kv_q8 -= 1;
    p.reserve.kv_q4 += 1;
    let a = audit(&tensors, CTX, &weights, &p)?;
    assert_eq!(a["matches"], false);
    assert_eq!(a["deltas"]["kv_q8"], 1);
    assert_eq!(a["deltas"]["kv_q4"], -1);
    assert_eq!(a["deltas"]["gpu_required"], 0);
    Ok(())
}

#[test]
fn cpu_mirror_is_not_a_mapping() -> Result<()> {
    let data = tensors(false);
    let mut w = Weights::from_tensors(&data)?;
    w.shared = Some(spill::Shared {
        physical: Some(1024 * MIB),
        weights: 0,
    });
    let b = Budgets {
        readings: Value::Null,
        gpu_cap: u64::MAX,
        gpu_available: u64::MAX,
        host_headroom: 0,
        host_available: u64::MAX,
    };
    let planner = Planner {
        weights: &w,
        chunk: 512,
        threads: 1,
        cpu_activations: CpuActivations::Fp32,
        kernels: Kernels::default(),
        fixed: Some(40),
        budget: &b,
    };
    let mut p = planner.place(CTX);
    p.mirror_from = Some(0);
    p.host_required += p.gpu_expert_bytes;
    let a = audit(&data, CTX, &w, &p)?;
    assert_eq!(a["matches"], true);
    let h = &a["shared"]["resources"]["host"];
    assert_eq!(h["mapped_experts"], 0);
    assert_eq!(h["pageable_experts"], w.experts);
    Ok(())
}

// Each layer has its own (gate, up, down) triple, so its own slot size.
fn quant_mix(shift: usize) -> Result<Vec<Tensor>> {
    use WeightEncoding::*;
    const MIX: [WeightEncoding; 11] = [
        IQ1_S, IQ1_M, IQ2_XXS, IQ3_XXS, Q3_K, MXFP4, NVFP4, BF16, Q8_0, IQ4_XS, F32,
    ];
    let mut out = tensors(false);
    out.retain(|t| t.role != Role::Expert);
    for layer in 0..LAYERS {
        for (i, (name, dims)) in [
            ("gate", [2048, 512, 256]),
            ("up", [2048, 512, 256]),
            ("down", [512, 2048, 256]),
        ]
        .into_iter()
        .enumerate()
        {
            let encoding = MIX[(layer + i * shift) % MIX.len()];
            out.push(Tensor {
                name: format!("blk.{layer}.ffn_{name}_exps.weight"),
                role: Role::Expert,
                stored_bytes: encoding.bytes(&dims)?,
                dims: dims.to_vec(),
                encoding,
                layout: Layout::BlockLe,
                offset: 0,
                source: 0,
                sha256: String::new(),
            });
        }
    }
    Ok(out)
}

#[test]
fn synthetic_quant_mixes_have_no_deltas() -> Result<()> {
    for shift in 0..4 {
        let tensors = quant_mix(shift)?;
        for mtp in [false, true] {
            let mut weights = Weights::from_tensors(&tensors)?;
            if mtp {
                weights.active_mtp = std::mem::take(&mut weights.inactive_mtp);
            }
            let p = place(&weights, KvValue::Q8, false);
            let a = audit(&tensors, CTX, &weights, &p)?;
            assert_eq!(a["matches"], true, "{}", a["deltas"]);
            let l = &a["layers"];
            assert_ne!(l[2]["gpu_expert_bytes"], l[1]["gpu_expert_bytes"]);
        }
    }
    Ok(())
}

#[cfg(feature = "dflash-eval")]
#[test]
fn dflash_charges_its_own_weights_and_no_native_mtp() -> Result<()> {
    use crate::resident::dflash::PINNED_BYTES;
    let tensors = quant_mix(1)?;
    let place_draft = |bytes: Option<u64>| -> Result<_> {
        let mut weights = Weights::from_tensors(&tensors)?;
        weights.dflash = bytes;
        let mut p = place(&weights, KvValue::Q8, false);
        let a = audit(&tensors, CTX, &weights, &p)?;
        assert_eq!(a["matches"], true, "{}", a["deltas"]);
        assert_eq!(a["deltas"]["dflash_gpu"], 0);
        p.reserve.dflash_gpu += 64;
        let bad = audit(&tensors, CTX, &weights, &p)?;
        assert_eq!(bad["matches"], false);
        assert_eq!(bad["deltas"]["dflash_gpu"], -64);
        p.reserve.dflash_gpu -= 64;
        assert_eq!(weights.active_mtp, 0);
        assert_eq!((p.reserve.mtp_weights, p.reserve.mtp_cache), (0, 0));
        assert_eq!(a["totals"]["mtp_cache"], 0);
        // Block 40 stays on disk, outside both the device and host totals.
        assert_eq!(a["totals"]["inactive_mtp"], 789);
        Ok(p)
    };
    let plain = place_draft(None)?;
    let original = place_draft(Some(PINNED_BYTES as u64))?;
    let small = place_draft(Some(231_000_064))?;
    assert_eq!(plain.reserve.dflash_gpu, 0);
    assert_eq!(
        original.gpu_required - small.gpu_required,
        PINNED_BYTES as u64 - 231_000_064
    );
    assert_eq!(original.host_required, small.host_required);
    let draft = original.reserve.dflash_gpu + original.reserve.verify_states;
    assert_eq!(original.gpu_required - plain.gpu_required, draft);
    Ok(())
}
