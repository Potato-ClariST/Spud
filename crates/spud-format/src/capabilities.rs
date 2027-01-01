//! Static operator coverage for the native HIP runtime. Independent of the
//! pack version, live hardware, memory budget and payload verification.
use crate::{
    Tensor,
    graph::Role,
    layout::Encoding::{self, *},
};
use anyhow::{Context, Result, ensure};

pub const VERSION: u32 = 1;

#[derive(Clone, Copy)]
pub struct Weight<'a> {
    pub name: &'a str,
    pub role: Role,
    pub encoding: Encoding,
    pub dims: &'a [u64],
    pub stored_bytes: u64,
}

impl<'a> From<&'a Tensor> for Weight<'a> {
    fn from(t: &'a Tensor) -> Self {
        Self {
            name: &t.name,
            role: t.role,
            encoding: t.encoding,
            dims: &t.dims,
            stored_bytes: t.stored_bytes,
        }
    }
}

/// Gate, up and down can each use any encoding of the universal operators.
/// Tuned kernels cover the common triples, the generic grids all others.
pub fn expert_triple(gate: Encoding, up: Encoding, down: Encoding) -> bool {
    [gate, up, down].iter().all(|&e| dense_type(e).is_some())
}

// Shared by streaming and resident launches of the projection kernels.
pub fn projection_kind(enc: Encoding) -> Option<u32> {
    Some(match enc {
        F32 => 0,
        F16 => 1,
        BF16 => 2,
        Q8_0 => 3,
        Q4_K => 4,
        Q5_K => 5,
        Q6_K => 6,
        IQ4_XS => 7,
        IQ4_NL => 8,
        Q8_K => 9,
        IQ3_XXS => 10,
        IQ2_S => 11,
        IQ3_S => 12,
        _ => return None,
    })
}

/// This dispatcher uses the dedicated dense code object. Keep the
/// original UD matrix table strict even when an encoding has another path.
pub fn dense_kind(t: &Weight<'_>) -> Result<u32> {
    ensure!(
        t.role == Role::Decoder && t.stored_bytes == t.encoding.bytes(t.dims)?,
        "invalid dense tensor {}",
        t.name
    );
    if t.dims.len() == 1 {
        ensure!(t.encoding == F32, "dense gains must be F32");
        return Ok(0);
    }
    ensure!(t.dims.len() == 2, "invalid matrix {}", t.name);
    dense_type(t.encoding).context("missing dense operator")
}

/// Stable GPU type IDs for every universal matrix operator. This table
/// covers weight matrices only. Scalar gains, routers and cache formats
/// keep their own constraints.
#[cfg(not(feature = "matrix-trial"))]
pub const MATRIX_ENCODINGS: [Encoding; 25] = [
    F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_K, IQ3_XXS, IQ2_S, IQ3_S, Q4_0,
    Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, MXFP4, IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M, NVFP4,
];
#[cfg(feature = "matrix-trial")]
pub const MATRIX_ENCODINGS: [Encoding; 29] = [
    F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_K, IQ3_XXS, IQ2_S, IQ3_S, Q4_0,
    Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, MXFP4, IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M, NVFP4, Q1_0, Q2_0, TQ1_0,
    TQ2_0,
];

pub fn dense_type(e: Encoding) -> Option<u32> {
    Some(match e {
        Q4_0 => 13,
        Q4_1 => 14,
        Q5_0 => 15,
        Q5_1 => 16,
        Q2_K => 17,
        Q3_K => 18,
        MXFP4 => 19,
        IQ2_XXS => 20,
        IQ2_XS => 21,
        IQ1_S => 22,
        IQ1_M => 23,
        NVFP4 => 24,
        #[cfg(feature = "matrix-trial")]
        Q1_0 => 25,
        #[cfg(feature = "matrix-trial")]
        Q2_0 => 26,
        #[cfg(feature = "matrix-trial")]
        TQ1_0 => 27,
        #[cfg(feature = "matrix-trial")]
        TQ2_0 => 28,
        _ => return projection_kind(e),
    })
}

pub fn nemochonk_kind(t: &Weight<'_>) -> Result<u32> {
    ensure!(
        t.stored_bytes == t.encoding.bytes(t.dims)?,
        "invalid nemochonk tensor size for {}",
        t.name
    );
    if t.role == Role::Expert {
        ensure!(
            t.dims.len() == 3,
            "expected 3D expert tensor for {}",
            t.name
        );
        #[cfg(not(feature = "matrix-trial"))]
        ensure!(
            matches!(
                t.encoding,
                MXFP4 | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S
            ),
            "unsupported NemoChonk expert encoding {:?} for {}",
            t.encoding,
            t.name
        );
        #[cfg(feature = "matrix-trial")]
        // Both directions use complete groups of 32 Q8_1 values. Larger
        // weight blocks are checked by encoding.bytes() above.
        ensure!(
            t.dims.iter().all(|&n| n > 0) && t.dims[..2].iter().all(|n| n.is_multiple_of(32)),
            "invalid Nano expert dimensions for {}",
            t.name
        );
        return dense_type(t.encoding).with_context(|| {
            format!(
                "unsupported NemoChonk expert encoding {:?} for {}",
                t.encoding, t.name
            )
        });
    }
    ensure!(t.role == Role::Decoder, "unexpected role for {}", t.name);
    if t.dims.len() == 1
        || t.name.contains("hc_")
        || t.name.ends_with("ssm_conv1d.weight")
        || t.name.ends_with("ffn_gate_inp.weight")
        || t.name.ends_with("indexer.proj.weight")
    {
        ensure!(
            t.encoding == F32,
            "expected F32 for {} (found {:?})",
            t.name,
            t.encoding
        );
        return Ok(0);
    }
    ensure!(t.dims.len() == 2, "invalid matrix rank for {}", t.name);
    dense_type(t.encoding).with_context(|| {
        format!(
            "unsupported nemochonk matrix {:?} for {}",
            t.encoding, t.name
        )
    })
}

/// The quantized dot products take rows of whole 256-value activation groups
/// and write four outputs per wave. The first ten type IDs have FP32 kernels
/// for every other shape.
fn matrix_kind(t: &Weight<'_>) -> Result<u32> {
    let kind =
        dense_type(t.encoding).with_context(|| format!("unsupported matrix {:?}", t.encoding))?;
    let &[cols, rows] = t.dims else {
        anyhow::bail!("invalid matrix rank for {}", t.name);
    };
    ensure!(
        t.stored_bytes == t.encoding.bytes(t.dims)?,
        "invalid size of {}",
        t.name
    );
    ensure!(
        kind < 10
            || t.name == "token_embd.weight"
            || matches!(t.encoding, Q1_0 | Q2_0 | TQ1_0 | TQ2_0)
            || (cols.is_multiple_of(256) && rows.is_multiple_of(4)),
        "unsupported {:?} matrix shape {:?} for {}",
        t.encoding,
        t.dims,
        t.name
    );
    Ok(kind)
}

pub fn kind(t: &Weight<'_>) -> Result<u32> {
    let e = t.encoding;
    let strict = if t.role == Role::Expert || t.dims.len() == 3 {
        ensure!(
            t.dims.len() == 3 && t.stored_bytes == e.bytes(t.dims)?,
            "invalid expert matrix {}",
            t.name
        );
        return dense_type(e).with_context(|| format!("unsupported expert encoding {e:?}"));
    } else if t.name.ends_with("ple_conv1d.weight") {
        matches!(e, F16 | BF16)
    } else if t.dims.len() == 1 || t.name.ends_with("ssm_conv1d.weight") {
        e == F32
    } else {
        return matrix_kind(t);
    };
    ensure!(strict, "unsupported resident {} encoding {e:?}", t.name);
    projection_kind(e).context("missing plain kernel")
}

pub fn check_mtp(weights: &[Weight<'_>]) -> Result<()> {
    ensure!(
        weights.iter().any(|t| t.role == Role::Mtp),
        "missing MTP block 40"
    );
    for t in weights.iter().filter(|t| t.role == Role::Mtp) {
        let name = t
            .name
            .strip_prefix("blk.40.")
            .context("unexpected MTP block")?;
        let valid = if t.dims.len() == 1 || name == "ffn_gate_inp.weight" {
            t.encoding == F32
        } else if t.dims.len() == 3 {
            dense_type(t.encoding).is_some() && t.stored_bytes == t.encoding.bytes(t.dims)?
        } else {
            matrix_kind(t).is_ok()
        };
        ensure!(
            valid,
            "unsupported MTP encoding {:?} for {}",
            t.encoding,
            t.name
        );
    }
    Ok(())
}

pub fn check_decoder(weights: &[Weight<'_>], rdna4: bool, device_routing: bool) -> Result<()> {
    // Whole expert prefixes by ID, then by layer, exactly as in Planner::place.
    for id in 0..40 {
        let expert = |part: &str| -> Result<Encoding> {
            let name = format!("blk.{id}.ffn_{part}_exps.weight");
            Ok(weights
                .iter()
                .find(|t| t.name == name)
                .context("missing routed weight")?
                .encoding)
        };
        let (gate, up, down) = (expert("gate")?, expert("up")?, expert("down")?);
        ensure!(
            expert_triple(gate, up, down),
            "decoder block {id}: unsupported expert triple {gate:?}/{up:?}/{down:?}"
        );
        ensure!(
            rdna4 || (gate, up, down) == (IQ4_XS, IQ4_XS, Q4_K),
            "these routed experts require RDNA4 kernels"
        );
    }

    for t in weights {
        if !matches!(t.role, Role::Decoder | Role::Expert) {
            continue;
        }
        let kind = kind(t).with_context(|| format!("checking {}", t.name))?;
        ensure!(
            rdna4 || kind < 10 || t.name == "token_embd.weight",
            "{} requires RDNA4 kernels",
            t.name
        );
        if device_routing && t.name.ends_with(".ffn_gate_inp.weight") {
            ensure!(
                t.encoding == F32,
                "device routing needs an F32 router for {}",
                t.name
            );
        }
        ensure!(
            t.stored_bytes <= 2 << 30,
            "{} exceeds the resident tensor size",
            t.name
        );
    }
    Ok(())
}

pub fn vision_encoding(e: Encoding) -> bool {
    matches!(e, BF16 | F32)
}

#[cfg(test)]
mod tests {
    use super::*;

    use super::MATRIX_ENCODINGS as ALL;

    fn weight<'a>(name: &'a str, role: Role, encoding: Encoding, dims: &'a [u64]) -> Weight<'a> {
        Weight {
            name,
            role,
            encoding,
            dims,
            stored_bytes: encoding.bytes(dims).unwrap(),
        }
    }

    #[test]
    #[cfg(not(feature = "matrix-trial"))]
    fn nano_checks_expert_formats_separately_from_dense_weights() {
        for enc in ALL {
            let up = weight(
                "blk.6.ffn_up_exps.weight",
                Role::Expert,
                enc,
                &[768, 4096, 512],
            );
            let supported = matches!(
                enc,
                MXFP4 | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S
            );
            assert_eq!(nemochonk_kind(&up).is_ok(), supported, "{enc:?}");
            let dense = weight("blk.6.attn_q.weight", Role::Decoder, enc, &[4096, 4096]);
            assert_eq!(nemochonk_kind(&dense).unwrap(), dense_type(enc).unwrap());
        }
    }

    #[test]
    #[cfg(feature = "matrix-trial")]
    fn nano_uses_the_same_matrix_formats_in_both_expert_directions() {
        for enc in ALL {
            let up = weight(
                "blk.6.ffn_up_exps.weight",
                Role::Expert,
                enc,
                &[768, 4096, 512],
            );
            let down = weight(
                "blk.6.ffn_down_exps.weight",
                Role::Expert,
                enc,
                &[4096, 768, 512],
            );
            assert_eq!(nemochonk_kind(&up).unwrap(), dense_type(enc).unwrap());
            assert_eq!(nemochonk_kind(&down).unwrap(), dense_type(enc).unwrap());
            let dense = weight("blk.6.attn_q.weight", Role::Decoder, enc, &[4096, 4096]);
            assert_eq!(nemochonk_kind(&dense).unwrap(), dense_type(enc).unwrap());
        }
        let bad = weight(
            "blk.6.ffn_up_exps.weight",
            Role::Expert,
            Q4_K,
            &[768, 4095, 512],
        );
        assert!(nemochonk_kind(&bad).is_err());
    }

    #[test]
    fn every_encoding_fits_matrices_experts_and_embeddings() {
        for (id, enc) in ALL.into_iter().enumerate() {
            assert_eq!(dense_type(enc), Some(id as u32));
            for (name, role, dims) in [
                ("token_embd.weight", Role::Decoder, &[2048u64, 248320][..]),
                ("blk.3.attn_q.weight", Role::Decoder, &[2048, 4096]),
                (
                    "blk.0.hc_attn_down_inject.weight",
                    Role::Decoder,
                    &[8192, 260],
                ),
                ("blk.7.ffn_up_exps.weight", Role::Expert, &[2048, 512, 256]),
            ] {
                let mut t = weight(name, role, enc, dims);
                assert_eq!(kind(&t).unwrap(), id as u32, "{name} {enc:?}");
                t.stored_bytes -= 1;
                assert!(kind(&t).is_err());
            }
            for other in ALL {
                assert!(expert_triple(enc, other, IQ3_S) && expert_triple(Q4_K, enc, other));
            }
            let experts = weight(
                "blk.40.ffn_up_exps.weight",
                Role::Mtp,
                enc,
                &[2048, 512, 256],
            );
            assert_eq!(kind(&experts).unwrap(), id as u32);
            assert!(
                check_mtp(&[
                    weight("blk.40.attn_q.weight", Role::Mtp, enc, &[2048, 4096]),
                    weight(
                        "blk.40.ffn_up_exps.weight",
                        Role::Mtp,
                        enc,
                        &[2048, 512, 256]
                    ),
                ])
                .is_ok()
            );
        }
        assert_eq!(
            expert_triple(IQ4_XS, IQ4_XS, TQ1_0),
            cfg!(feature = "matrix-trial")
        );
    }

    #[test]
    fn plain_tensors_stay_strict() {
        for enc in ALL {
            let t = |name, dims| kind(&weight(name, Role::Decoder, enc, dims)).is_ok();
            assert_eq!(t("blk.0.attn_norm.weight", &[2048]), enc == F32);
            assert_eq!(t("blk.0.ssm_conv1d.weight", &[256, 8192]), enc == F32);
            assert_eq!(
                t("blk.1.ple_conv1d.weight", &[256, 8192]),
                matches!(enc, F16 | BF16)
            );
            let router = weight("blk.40.ffn_gate_inp.weight", Role::Mtp, enc, &[2048, 256]);
            assert_eq!(check_mtp(&[router]).is_ok(), enc == F32);
        }
    }

    #[test]
    fn reject_unsupported_operator_before_allocating() {
        // No FP32 fallback exists for these blocks and shapes.
        for (enc, dims) in [(MXFP4, [2048, 6]), (NVFP4, [128, 512])] {
            assert!(kind(&weight("blk.0.x.weight", Role::Decoder, enc, &dims)).is_err());
        }
        assert!(kind(&weight("blk.0.x.weight", Role::Decoder, Q8_0, &[128, 6])).is_ok());
        assert!(!vision_encoding(Q5_K));
    }

    #[test]
    #[cfg(feature = "matrix-trial")]
    fn short_native_blocks_can_have_partial_output_waves() {
        for enc in [Q1_0, Q2_0, TQ1_0, TQ2_0] {
            let cols = enc.block().0 as u64;
            let dims = [cols, 3];
            let mut t = weight("blk.0.attn_q.weight", Role::Decoder, enc, &dims);
            assert_eq!(kind(&t).unwrap(), dense_type(enc).unwrap());
            t.stored_bytes -= 1;
            assert!(kind(&t).is_err());
        }
    }
}
