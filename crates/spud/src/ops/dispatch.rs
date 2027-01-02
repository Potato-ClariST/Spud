//! Resident GPU dispatch. Inputs are the actual weight encoding, shape,
//! activation layout and available scratch. Model adapters own graph semantics.
use super::*;
use spud_format::layout::Encoding::*;
use std::ffi::CStr;
mod planes;
pub(in crate::resident) use planes::{PlaneMath, plane};
mod product;
pub(in crate::resident) use product::{Product, Schedule};
mod scratch;
pub(in crate::resident) use scratch::{activation_bytes, packed_bytes};

/// The additional projection schedules use original-order matrices and
/// fresh operands. A recorded verifier keeps its original launch contract.
pub(in crate::resident) fn shared(g: &Gpu) -> bool {
    #[cfg(feature = "matrix-trial")]
    {
        g.policy.decode.projections
            && g.window.is_none()
            && !g.capturing()
            && g.packed_iq.is_empty()
    }
    #[cfg(not(feature = "matrix-trial"))]
    {
        let _ = g;
        false
    }
}

macro_rules! symbol {
    ($($part:literal),+) => {
        const {
            match CStr::from_bytes_with_nul(concat!($($part,)+ "\0").as_bytes()) {
                Ok(name) => name,
                Err(_) => panic!("invalid kernel name"),
            }
        }
    };
}
mod half;
#[cfg(test)]
pub(in crate::resident) use half::HalfKernels;
pub(in crate::resident) use half::half_kernels;

macro_rules! kernel {
    ($enc:expr, $prefix:literal) => {
        match $enc {
            F32 => symbol!($prefix, "f32"),
            F16 => symbol!($prefix, "f16"),
            BF16 => symbol!($prefix, "bf16"),
            Q8_0 => symbol!($prefix, "q8"),
            Q4_K => symbol!($prefix, "q4"),
            Q5_K => symbol!($prefix, "q5"),
            Q6_K => symbol!($prefix, "q6"),
            Q8_K => symbol!($prefix, "q8k"),
            IQ4_XS => symbol!($prefix, "iq4"),
            IQ3_S => symbol!($prefix, "iq3"),
            IQ3_XXS => symbol!($prefix, "iq3xxs"),
            IQ2_S => symbol!($prefix, "iq2s"),
            IQ4_NL => symbol!($prefix, "nl"),
            Q4_0 => symbol!($prefix, "q4_0"),
            Q4_1 => symbol!($prefix, "q4_1"),
            Q5_0 => symbol!($prefix, "q5_0"),
            Q5_1 => symbol!($prefix, "q5_1"),
            Q2_K => symbol!($prefix, "q2"),
            Q3_K => symbol!($prefix, "q3"),
            MXFP4 => symbol!($prefix, "mxfp4"),
            IQ2_XXS => symbol!($prefix, "iq2xxs"),
            IQ2_XS => symbol!($prefix, "iq2xs"),
            IQ1_S => symbol!($prefix, "iq1s"),
            IQ1_M => symbol!($prefix, "iq1m"),
            NVFP4 => symbol!($prefix, "nvfp4"),
            Q1_0 => symbol!($prefix, "q1_0"),
            Q2_0 => symbol!($prefix, "q2_0"),
            TQ1_0 => symbol!($prefix, "tq1_0"),
            TQ2_0 => symbol!($prefix, "tq2_0"),
        }
    };
}

/// Row-major Q8_1 dots of independent rows, one wave per four outputs.
pub(in crate::resident) fn vector_kernel(enc: Encoding) -> Result<&'static CStr> {
    Ok(kernel!(enc, "mmvq_"))
}

/// The same dots for up to four rows per weight traversal.
pub(in crate::resident) fn window_kernel(enc: Encoding) -> Result<&'static CStr> {
    Ok(kernel!(enc, "window_"))
}

/// One row through gate and up with their SwiGLU.
pub fn pair_kernel(enc: Encoding) -> Result<&'static CStr> {
    ensure!(
        !matches!(enc, F32 | F16 | BF16),
        "no fused pair for {enc:?}"
    );
    Ok(kernel!(enc, "pair_"))
}

/// Per-direction slot kernels share the standard suffixes. The original
/// MXFP4 half kernels predate the suffix convention.
pub(in crate::resident) fn slot_kernels(enc: Encoding, up: bool) -> Result<[&'static CStr; 3]> {
    Ok(if up {
        [
            kernel!(enc, "expert_up_"),
            kernel!(enc, "expert_tile_up_"),
            if enc == MXFP4 {
                c"p16_run_up"
            } else {
                kernel!(enc, "p16_run_up_")
            },
        ]
    } else {
        [
            kernel!(enc, "expert_down_"),
            kernel!(enc, "expert_tile_down_"),
            if enc == MXFP4 {
                c"p16_run_down"
            } else {
                kernel!(enc, "p16_run_down_")
            },
        ]
    })
}

/// These formats have native row dots and no transposed tile loader.
pub(in crate::resident) fn native_low_bits(enc: Encoding) -> bool {
    matches!(enc, Q1_0 | Q2_0 | TQ1_0 | TQ2_0)
}

/// Vector layout only. Each wave emits a complete set of channels.
/// Keep small matrices on the general grid to preserve parallelism.
#[cfg(feature = "matrix-trial")]
fn verify_kernel(enc: Encoding, k: usize, n: usize, rows: usize) -> Option<(&'static CStr, usize)> {
    if !(2..=9).contains(&rows) || !n.is_multiple_of(4) || !k.is_multiple_of(256) {
        return None;
    }
    macro_rules! panel {
        ($name:literal) => {
            [
                symbol!("sp_", $name, "_verify_2"),
                symbol!("sp_", $name, "_verify_3"),
                symbol!("sp_", $name, "_verify_4"),
                symbol!("sp_", $name, "_verify_5"),
                symbol!("sp_", $name, "_verify_6"),
                symbol!("sp_", $name, "_verify_7"),
                symbol!("sp_", $name, "_verify_8"),
                symbol!("sp_", $name, "_verify_9"),
            ][rows - 2]
        };
    }
    Some(match (enc, k) {
        (IQ3_XXS, _) => (panel!("iq3"), if rows <= 5 { 2 } else { 4 }),
        (Q5_K, 6656) if n >= 4096 => (panel!("q5k"), 4),
        (IQ3_S, 6656) if n >= 4096 => (panel!("iq3s"), 4),
        (IQ2_XS, 4096) if n >= 4096 => (panel!("iq2xs"), 4),
        _ => return None,
    })
}

/// The product of `rows` layout 0 rows with a whole matrix of `k` columns and
/// `n` outputs, for every model. Each result has the bits of a single row.
pub fn vectors(
    g: &Gpu,
    label: &str,
    (enc, data): (Encoding, Span),
    [k, n]: [usize; 2],
    q: Span,
    y: Span,
    rows: usize,
) -> Result<()> {
    ensure!(enc.bytes(&[k as u64, n as u64])? <= data.size() as u64);
    ensure!(
        rows > 0
            && k.is_multiple_of(32)
            && rows <= y.size() / 4 / n
            && rows <= q.size() / 36 / (k / 32)
    );
    #[cfg(feature = "matrix-trial")]
    if g.verifying
        && let Some((symbol, channels)) = verify_kernel(enc, k, n, rows)
    {
        return g.grid(
            symbol,
            label,
            [n.div_ceil(4 * channels), 1],
            128,
            &mut [
                data.into(),
                q.into(),
                y.into(),
                u32::try_from(k)?.into(),
                u32::try_from(n)?.into(),
            ],
        );
    }
    if enc == Q8_K && rows >= 8 && g.window.is_none() {
        return g.grid(
            c"op_q8k_tile",
            label,
            [n, rows.div_ceil(8)],
            32,
            &mut [
                data.into(),
                q.into(),
                y.into(),
                u32::try_from(k)?.into(),
                u32::try_from(n)?.into(),
                u32::try_from(rows)?.into(),
            ],
        );
    }
    // Keep short windows on the ordered vector path. Long native prompts use a
    // 64-row descriptor with a final partial group when necessary.
    if rows > 8 && g.window.is_none() && native_low_bits(enc) {
        return g.grid(
            tile_kernel(enc, true)?,
            label,
            [n.div_ceil(4), rows.div_ceil(64)],
            128,
            &mut [
                data.into(),
                q.into(),
                y.into(),
                u32::try_from(k)?.into(),
                u32::try_from(n)?.into(),
                u32::try_from(rows)?.into(),
                0u32.into(),
                crate::resident::gpu::Argument::Buffer(0),
            ],
        );
    }
    #[cfg(feature = "matrix-trial")]
    if rows == 1
        && crate::resident::weights::quant::try_row(g, label, (enc, data), None, [k, n], q, y)?
    {
        return Ok(());
    }
    #[cfg(feature = "matrix-trial")]
    if wave_enabled(g)
        && (u64::from(q) | u64::from(y)).is_multiple_of(4)
        && let Some(name) = wave(enc, k, n, rows)
    {
        g.grid(
            name,
            label,
            [n.div_ceil(4), rows.div_ceil(4)],
            128,
            &mut [
                data.into(),
                crate::resident::gpu::Argument::Buffer(0),
                q.into(),
                y.into(),
                (k as u32).into(),
                (n as u32).into(),
            ],
        )?;
        return Ok(());
    }
    let one = rows == 1;
    #[cfg(feature = "matrix-trial")]
    if one
        && crate::ops::decode::project(
            g,
            crate::ops::Matrix { enc, data, k, n },
            None,
            q,
            y,
            Some(label),
        )?
    {
        return Ok(());
    }
    let mut args = [
        data.into(),
        q.into(),
        y.into(),
        u32::try_from(k)?.into(),
        u32::try_from(n)?.into(),
        if one {
            crate::resident::gpu::Argument::U64(0)
        } else {
            u32::try_from(rows)?.into()
        },
        0u32.into(),
    ];
    g.grid(
        if one {
            vector_kernel(enc)?
        } else {
            window_kernel(enc)?
        },
        label,
        [n.div_ceil(4), rows.div_ceil(4)],
        128,
        &mut args[..if one { 7 } else { 6 }],
    )
}

/// Grouped prompt tiles. `wide` selects 64 input columns. An encoding without
/// a 16-column variant uses its wide kernel, which accepts shorter runs.
pub(in crate::resident) fn tile_kernel(enc: Encoding, wide: bool) -> Result<&'static CStr> {
    let [short, long] = match enc {
        Q8_0 => [c"mmq_q8_16", c"mmq_q8"],
        Q4_K => [c"mmq_q4", c"mmq_q4_64"],
        Q5_K => [c"mmq_q5_16", c"mmq_q5"],
        Q6_K => [c"mmq_q6_16", c"mmq_q6"],
        IQ4_XS => [c"mmq_iq4", c"mmq_iq4_64"],
        IQ3_S => [c"mmq_iq3", c"mmq_iq3_64"],
        IQ3_XXS => [c"mmq_iq3xxs_16", c"mmq_iq3xxs_64"],
        IQ2_S => [c"mmq_iq2s_16", c"mmq_iq2s_64"],
        IQ2_XS => [c"mmq_iq2xs_16", c"mmq_op_21"],
        IQ2_XXS => [c"mmq_iq2xxs_16", c"mmq_op_20"],
        IQ4_NL => [c"mmq_op_8"; 2],
        Q4_0 => [c"mmq_op_13"; 2],
        Q4_1 => [c"mmq_op_14"; 2],
        Q5_0 => [c"mmq_op_15"; 2],
        Q5_1 => [c"mmq_op_16"; 2],
        Q2_K => [c"mmq_op_17"; 2],
        Q3_K => [c"mmq_op_18"; 2],
        MXFP4 => [c"mmq_op_19"; 2],
        IQ1_S => [c"mmq_op_22"; 2],
        NVFP4 => [c"mmq_op_24"; 2],
        // No tile loader. These reuse the vector dots for every pair.
        Q8_K => [c"prompt_q8k"; 2],
        IQ1_M => [c"prompt_iq1m"; 2],
        Q1_0 | Q2_0 | TQ1_0 | TQ2_0 => [kernel!(enc, "prompt_"); 2],
        F32 => [c"prompt_f32"; 2],
        F16 => [c"prompt_f16"; 2],
        BF16 => [c"prompt_bf16"; 2],
    };
    Ok(if wide { long } else { short })
}

/// Full, contiguous matrix tiles. Use one policy for every model. Only
/// callers that split a short final panel may use an incomplete 128 tile.
pub(in crate::resident) fn matrix_tile(
    enc: Encoding,
    [k, outputs]: [usize; 2],
    rows: usize,
    schedule: Schedule,
) -> Result<(&'static CStr, usize)> {
    ensure!(
        dense_layout(enc, false) != 0,
        "no transposed tile for {enc:?}"
    );
    let aligned = outputs.is_multiple_of(128) && k.is_multiple_of(256);
    let complete = aligned && rows.is_multiple_of(128);
    let split = aligned && schedule != Schedule::Whole && rows >= 512;
    let full_width = complete && schedule != Schedule::Split;
    Ok(match enc {
        Q4_K | Q5_K | Q6_K
            if outputs >= 512 && schedule != Schedule::Whole && (complete || split) =>
        {
            let kernel = match enc {
                Q4_K => c"mmq_dense_q4_128",
                Q5_K => c"mmq_tile_dense_q5_128",
                _ => c"mmq_tile_dense_q6_128",
            };
            (kernel, 128)
        }
        Q4_K if full_width => (c"mmq_dense_q4_128", 128),
        Q5_K if full_width => (c"mmq_dense_q5_128", 128),
        Q6_K if full_width => (c"mmq_dense_q6_128", 128),
        IQ3_XXS if full_width => (c"mmq_dense_iq3xxs_128", 128),
        IQ2_S if full_width => (c"mmq_dense_iq2s_128", 128),
        IQ3_S if full_width => (c"mmq_dense_iq3s_128", 128),
        Q8_0 if full_width => (c"mmq_dense_q8_128", 128),
        Q8_0 if aligned && schedule != Schedule::Whole => (c"mmq_tile_dense_q8_64", 64),
        Q8_0 if outputs.is_multiple_of(128) && schedule != Schedule::Whole => (c"mmq_q8_full", 64),
        _ => (tile_kernel(enc, true)?, 64),
    })
}

/// Q8_1 activation layout: row-major (0), D4 (1), DS4 (2) or D2S6 (3).
/// Layout alone is not an operand identity. In particular Q6_K and Q8_0
/// both use layout 1, but pack_reference computes different scale groups.
pub(in crate::resident) fn dense_layout(enc: Encoding, vector: bool) -> u32 {
    if vector {
        return 0;
    }
    match enc {
        Q8_K | IQ1_M | F32 | F16 | BF16 | Q1_0 | Q2_0 | TQ1_0 | TQ2_0 => 0,
        Q4_K | Q5_K | Q4_0 | Q4_1 | Q5_1 | IQ1_S => 2,
        Q2_K => 3,
        _ => 1,
    }
}

/// Encodings stored as numbers. Dense matrices of these keep FP32 inputs.
pub(in crate::resident) fn plain(enc: Encoding) -> bool {
    matches!(enc, F32 | F16 | BF16)
}

/// The routed and window grids of one matrix, or of a gate/up pair. `only` is
/// the last argument of the pair's grids: 0 runs both halves, 1 only gate and 2
/// only up, for halves of different encodings.
#[derive(Clone, Copy)]
pub(in crate::resident) struct Grids {
    pub routed: &'static CStr,
    pub window: &'static CStr,
    pub only: u32,
}

impl Grids {
    pub fn gate_up(gate: Encoding, up: Encoding) -> Result<[Option<Self>; 2]> {
        let grids = |enc, only| -> Result<_> {
            Ok(Some(Self {
                routed: kernel!(enc, "routed_gu_"),
                window: kernel!(enc, "window_gu_"),
                only,
            }))
        };
        Ok(if gate == up {
            [grids(gate, 0)?, None]
        } else {
            [grids(gate, 1)?, grids(up, 2)?]
        })
    }

    pub fn down(enc: Encoding) -> Result<Self> {
        Ok(Self {
            routed: kernel!(enc, "routed_down_"),
            window: kernel!(enc, "window_down_"),
            only: 0,
        })
    }
}

#[test]
#[cfg(feature = "matrix-trial")]
fn low_bit_native_dispatch() -> Result<()> {
    for (enc, id, suffix) in [
        (Q1_0, 25, "q1_0"),
        (Q2_0, 26, "q2_0"),
        (TQ1_0, 27, "tq1_0"),
        (TQ2_0, 28, "tq2_0"),
    ] {
        assert_eq!(spud_format::capabilities::dense_type(enc), Some(id));
        assert!(native_low_bits(enc));
        for wide in [false, true] {
            assert_eq!(dense_layout(enc, wide), 0);
            assert_eq!(
                tile_kernel(enc, wide)?.to_str()?,
                format!("prompt_{suffix}")
            );
        }
        let [Some(gu), None] = Grids::gate_up(enc, enc)? else {
            panic!("expected a paired gate and up");
        };
        let down = Grids::down(enc)?;
        let [up, tile_up, run_up] = slot_kernels(enc, true)?;
        let [dn, tile_dn, run_dn] = slot_kernels(enc, false)?;
        for (name, prefix) in [
            (vector_kernel(enc)?, "mmvq"),
            (window_kernel(enc)?, "window"),
            (pair_kernel(enc)?, "pair"),
            (gu.routed, "routed_gu"),
            (gu.window, "window_gu"),
            (down.routed, "routed_down"),
            (down.window, "window_down"),
            (up, "expert_up"),
            (tile_up, "expert_tile_up"),
            (run_up, "p16_run_up"),
            (dn, "expert_down"),
            (tile_dn, "expert_tile_down"),
            (run_dn, "p16_run_down"),
        ] {
            assert_eq!(name.to_str()?, format!("{prefix}_{suffix}"));
        }
    }
    Ok(())
}

#[cfg(feature = "matrix-trial")]
pub(in crate::resident) fn cache_extension(enc: Encoding, gate: bool) -> Option<&'static CStr> {
    if !matches!(
        enc,
        IQ4_XS
            | Q6_K
            | Q8_0
            | Q8_K
            | IQ3_S
            | IQ3_XXS
            | IQ2_S
            | IQ2_XXS
            | IQ2_XS
            | Q2_K
            | Q3_K
            | IQ4_NL
            | MXFP4
            | NVFP4
    ) {
        return None;
    }
    Some(if gate {
        kernel!(enc, "window_gu_cache_")
    } else {
        kernel!(enc, "window_down_cache_")
    })
}

#[cfg(feature = "matrix-trial")]
fn wave_enabled(g: &Gpu) -> bool {
    g.policy.matrix.wave && !g.capturing() && g.window.is_none() && g.packed_iq.is_empty()
}

/// The caller has checked one layout-0 activation and matching Gate/Up matrices.
#[cfg(feature = "matrix-trial")]
pub(in crate::resident) fn wave_pair_kernel(
    g: &Gpu,
    enc: Encoding,
    k: usize,
    n: usize,
) -> Option<&'static CStr> {
    if !wave_enabled(g) {
        return None;
    }
    match (enc, k, n) {
        (Q8_K, 2048, 12288) => Some(c"gl2_q8k"),
        (TQ1_0, 2048, 4096 | 12288) => Some(c"gl2_tq1_0"),
        (TQ2_0, 2048, 4096 | 12288) => Some(c"gl2_tq2_0"),
        _ => None,
    }
}

/// Bounded to the measured short, contiguous Q8_1 projection family. No
/// changes to tiled Q8_K, routed descriptors, packed heads or graph capture.
#[cfg(feature = "matrix-trial")]
fn wave(enc: Encoding, k: usize, n: usize, rows: usize) -> Option<&'static CStr> {
    if k != 2048 || !matches!(n, 4096 | 12288) {
        return None;
    }
    match (enc, rows) {
        (IQ1_M, 1) if n == 4096 => Some(c"mv4_iq1m"),
        (Q4_0, 1) => Some(c"mv4_q4_0"),
        (Q4_1, 8) => Some(c"vr2_q4_1"),
        (TQ1_0, 1) => Some(c"mv4_tq1_0"),
        (TQ1_0, 4 | 8) => Some(c"vr2_tq1_0"),
        (TQ2_0, 1) => Some(c"mv4_tq2_0"),
        (IQ4_XS, 1) if n == 4096 => Some(c"mv4_iq4"),
        (IQ4_XS, 8) if n == 4096 => Some(c"vr2_iq4"),
        (Q6_K, 1) if n == 12288 => Some(c"mv4_q6"),
        (Q6_K, 8) => Some(c"vr2_q6"),
        (Q8_K, 4 | 8) => Some(c"vr2_q8k"),
        _ => None,
    }
}
