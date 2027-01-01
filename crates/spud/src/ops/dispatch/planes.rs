//! Unpacked floating point projections. Keep the FP32 input live for the
//! three-part BF16 WMMA path. F32 weights must be exactly representable
//! as BF16 before they can use it.
use super::*;

/// A wave reduction and a three-term BF16 product have different rounding.
/// Only the producer can certify that F32 weights are exactly BF16.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::resident) enum PlaneMath {
    Wave,
    Bf16Parts,
}

pub(in crate::resident) fn plane(
    g: &Gpu,
    label: &str,
    m: Matrix,
    [x, y]: [Span; 2],
    rows: usize,
    pitch: usize,
    math: PlaneMath,
) -> Result<()> {
    let kind = m.kind()?;
    ensure!(kind <= 2 && rows > 0 && pitch >= m.k);
    ensure!(math == PlaneMath::Wave || matches!(m.enc, F32 | BF16));
    ensure!(rows <= x.size() / 4 / pitch && rows <= y.size() / 4 / m.n);
    let units = g.policy.prompt16
        && math == PlaneMath::Bf16Parts
        && rows >= 32
        && m.k.is_multiple_of(64)
        && pitch.is_multiple_of(4)
        && (u64::from(m.data) | u64::from(x)).is_multiple_of(16);
    let (symbol, [r, t], threads) = match (m.enc, units, rows) {
        (F32, true, _) => (c"project_wmma_f32", [128, 32], 128),
        (BF16, true, _) if m.n > 2048 => (c"project_wmma_tall_bf16", [32, 128], 128),
        (BF16, true, _) => (c"project_wmma_bf16", [128, 32], 128),
        (F32, _, 32..) => (c"project_wide_f32", [32, 16], 256),
        (F16, _, 32..) => (c"project_wide_f16", [32, 16], 256),
        (BF16, _, 32..) => (c"project_wide_bf16", [32, 16], 256),
        (BF16, _, _) if m.n.is_multiple_of(4) => (c"project_short_bf16", [4, 4], 128),
        _ if pitch == m.k => {
            return g.grid(
                c"op_float",
                label,
                [m.n.div_ceil(4), rows],
                128,
                &mut [
                    m.data.into(),
                    x.into(),
                    y.into(),
                    kind.into(),
                    u32::try_from(m.k)?.into(),
                    u32::try_from(m.n)?.into(),
                ],
            );
        }
        _ => {
            let (block, bytes) = m.enc.block();
            return g.grid(
                c"project_tile",
                label,
                [m.n.div_ceil(4), rows.div_ceil(4)],
                128,
                &mut [
                    m.data.into(),
                    x.into(),
                    y.into(),
                    u32::try_from(m.n)?.into(),
                    u32::try_from(m.k)?.into(),
                    kind.into(),
                    u32::try_from(block)?.into(),
                    u32::try_from(bytes)?.into(),
                    u32::try_from(rows)?.into(),
                    u32::try_from(pitch)?.into(),
                ],
            );
        }
    };
    g.grid(
        symbol,
        label,
        [m.n.div_ceil(r), rows.div_ceil(t)],
        threads,
        &mut [
            m.data.into(),
            x.into(),
            y.into(),
            u32::try_from(m.n)?.into(),
            u32::try_from(m.k)?.into(),
            u32::try_from(rows)?.into(),
            u32::try_from(pitch)?.into(),
        ],
    )
}
