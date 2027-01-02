//! Decode and prefill selection depends only on encoding and geometry.
use super::dispatch::{activation_bytes, dense_layout, packed_bytes, pair_kernel, vectors};
use super::*;
#[cfg(feature = "matrix-trial")]
mod bundle;
#[cfg(feature = "matrix-trial")]
mod dual;
#[cfg(feature = "matrix-trial")]
use crate::resident::weights::quant::bytes16;
use crate::resident::weights::quant::{HALF_ROWS, pack16, whole16};
#[cfg(feature = "matrix-trial")]
pub use bundle::bundle;
#[cfg(feature = "matrix-trial")]
use std::ffi::CStr;
#[derive(Clone, Copy)]
pub struct Operand {
    pub(super) data: Span,
    pub(super) layout: u32,
    k: usize,
    rows: usize,
}
pub(super) const FLOAT: u32 = 4;
/// FP16 rows for the matrix units, see prompt16.hpp. Every encoding takes them.
pub(super) const HALF: u32 = 5;
fn layout(g: &Gpu, m: Matrix, rows: usize) -> Result<u32> {
    // Packing is part of the producer's precision contract. In particular
    // a floating-point router can consume a rounded FP16 prompt operand.
    // Select a schedule only after deciding which operand to produce.
    // Verification must keep the single-token Q8_1 rounding and wave
    // reduction even when the window reaches the MMQ prompt threshold.
    operand_layout(g.policy.prompt16, m, if g.verifying { 1 } else { rows })
}
fn operand_layout(prompt16: bool, m: Matrix, rows: usize) -> Result<u32> {
    let kind = m.kind()?;
    Ok(
        if prompt16 && rows >= HALF_ROWS && m.k.is_multiple_of(256) {
            HALF
        } else if kind <= 2 {
            FLOAT
        } else {
            let vector = rows < 8 || !m.k.is_multiple_of(256) || !m.n.is_multiple_of(64);
            dense_layout(m.enc, vector)
        },
    )
}
pub fn compatible(g: &Gpu, a: Matrix, b: Matrix, rows: usize) -> Result<bool> {
    Ok(a.k == b.k && layout(g, a, rows)? == layout(g, b, rows)?)
}
pub(super) fn view(g: &Gpu, m: Matrix, data: Span, rows: usize) -> Result<Operand> {
    let layout = layout(g, m, rows)?;
    let k = m.k;
    let bytes = activation_bytes(layout, k, rows).context("invalid activation size")?;
    ensure!(rows > 0 && bytes <= data.size(), "short activation buffer");
    Ok(Operand {
        data: data.part(0, bytes),
        layout,
        k,
        rows,
    })
}
/// Whether `out` holds `n` Q8_1 rows of `k` values. The transposed layouts have
/// whole groups of 128 values and 64 rows of guard.
fn fits(k: usize, n: usize, layout: u32, out: Span) -> bool {
    packed_bytes(layout, k, n).is_some_and(|bytes| out.size() >= bytes)
}

/// Layout 0 with ties to even and the scaled block sum for latent experts.
pub const EVEN: u32 = 6;
/// Round codes against the stored scale for a full affine group dot.
pub const EVEN_STORED: u32 = 7;
pub fn even_layout(enc: Encoding) -> u32 {
    match enc {
        Encoding::Q4_1 | Encoding::Q5_1 => EVEN_STORED,
        _ => EVEN,
    }
}

/// Q8_1 blocks of `k` values from each of `n` rows, `pitch` apart. `routes`
/// names the row of each pair. Layout 0 is contiguous. The others transpose
/// groups of 128 values and leave room for 64 dead rows, which the matrix
/// tiles read past the end.
#[allow(clippy::too_many_arguments)]
pub fn blocks(
    g: &Gpu,
    x: Span,
    pitch: usize,
    k: usize,
    n: usize,
    layout: u32,
    routes: Option<Span>,
    out: Span,
) -> Result<()> {
    ensure!(fits(k, n, layout, out), "short or unsupported Q8_1 rows");
    // The producers of routes keep them inside `x`. One row must fit anyway.
    let last = if routes.is_some() {
        0
    } else {
        n.saturating_sub(1)
    };
    ensure!(
        n == 0 || x.size() >= (last * pitch + k) * 4,
        "short input rows"
    );
    ensure!(routes.is_none_or(|r| r.size() >= n * 4), "short routes");
    // The stride and the row indices stay global across the HIP Y limit. A
    // full tile may route 65,536 pairs into one slab.
    let batch = if n > 65535 { 32768 } else { n.max(1) };
    for start in (0..n).step_by(batch) {
        g.grid(
            c"pack_rows",
            "pack_rows",
            [k.div_ceil(128), (n - start).min(batch)],
            128,
            &mut [
                x.into(),
                out.into(),
                u32::try_from(k)?.into(),
                u32::try_from(pitch)?.into(),
                layout.into(),
                ptr(routes),
                u32::try_from(n + 64)?.into(),
                u32::try_from(start)?.into(),
            ],
        )?;
    }
    Ok(())
}

/// How a gated activation multiplies. `Fp32` keeps the FP32 order of Qwen4.
#[derive(Clone, Copy)]
pub enum Glu {
    Swi,
    Ge,
    Fp32,
}

/// The gated activation of `n` rows, `pitch` apart, and its Q8_1 blocks in one
/// pass.
#[allow(clippy::too_many_arguments)]
pub fn glu(
    g: &Gpu,
    gate: Span,
    up: Span,
    [pitch, k]: [usize; 2],
    n: usize,
    layout: u32,
    glu: Glu,
    out: Span,
) -> Result<()> {
    ensure!(
        !matches!(layout, EVEN | EVEN_STORED) && fits(k, n, layout, out),
        "short or unsupported Q8_1 rows"
    );
    ensure!(n > 0 && gate.size().min(up.size()) >= ((n - 1) * pitch + k) * 4);
    launch!(
        g,
        c"pack_glu",
        (n * k).div_ceil(128),
        128,
        gate,
        up,
        out,
        u32::try_from(k)?,
        u32::try_from(pitch)?,
        layout,
        u32::try_from(n + 64)?,
        u32::try_from(n * k)?,
        glu as u32
    );
    Ok(())
}

pub fn pack(g: &Gpu, m: Matrix, x: Span, work: Span, rows: usize) -> Result<Operand> {
    ensure!(m.k > 0 && rows <= x.size() / 4 / m.k);
    if layout(g, m, rows)? == FLOAT {
        return view(g, m, x, rows);
    }
    let a = view(g, m, work, rows)?;
    if a.layout == HALF {
        pack16(g, x, m.k, m.k, rows, a.data)?;
        return Ok(a);
    }
    blocks(g, x, m.k, m.k, rows, a.layout, None, a.data)?;
    Ok(a)
}
/// Projections of the same input can share a packed operand. Preserve
/// the native layout of every matrix, including mixed quantization.
pub fn project_group(
    g: &Gpu,
    parts: &[(Matrix, Span)],
    x: Span,
    work: Span,
    rows: usize,
) -> Result<()> {
    let mut packed: Option<Operand> = None;
    for &(m, out) in parts {
        let input = match packed {
            Some(a) if a.k == m.k && a.layout == layout(g, m, rows)? => a,
            _ => pack(g, m, x, work, rows)?,
        };
        project(g, m, input, out, rows)?;
        packed = Some(input);
    }
    Ok(())
}
fn packed_iq(g: &Gpu, m: Matrix, up: Option<Matrix>, a: Operand, out: Span) -> Result<()> {
    ensure!(a.rows == 1 && a.layout == 0 && m.n.is_multiple_of(4));
    launch!(
        g,
        c"iq_decode",
        m.n / 4,
        128,
        m.data,
        ptr(up.map(|u| u.data)),
        a.data,
        out,
        m.k as u32,
        if m.enc == Encoding::IQ3_XXS {
            98u32
        } else {
            82u32
        }
    );
    Ok(())
}
pub fn project(g: &Gpu, m: Matrix, a: Operand, out: Span, rows: usize) -> Result<()> {
    ensure!(
        rows == a.rows
            && m.k == a.k
            && a.layout == layout(g, m, rows)?
            && rows <= out.size() / 4 / m.n
    );
    if g.packed_iq.contains(&u64::from(m.data)) {
        return packed_iq(g, m, None, a, out);
    }
    if a.layout == HALF {
        let shape = [m.k, m.n];
        return whole16(g, "prompt", (m.enc, m.data), shape, a.data, out, rows);
    }
    let (k, n) = (m.k as u32, m.n as u32);
    if a.layout == FLOAT {
        if dispatch::shared(g) {
            return dispatch::plane(
                g,
                "float",
                m,
                [a.data, out],
                rows,
                m.k,
                dispatch::PlaneMath::Wave,
            );
        }
        grid!(
            g,
            c"op_float",
            m.n.div_ceil(4),
            rows,
            128,
            m.data,
            a.data,
            out,
            m.kind()?,
            k,
            n
        );
    } else if a.layout == 0 {
        vectors(g, "vector", (m.enc, m.data), [m.k, m.n], a.data, out, rows)?;
    } else {
        dispatch::Product {
            matrix: m,
            input: a.data,
            output: out,
            rows,
        }
        .launch(g, "matrix", dispatch::Schedule::Whole)?;
    }
    Ok(())
}
pub fn pair(g: &Gpu, m: Matrix, up: Matrix, a: Operand, out: Span) -> Result<bool> {
    if a.rows != 1 || a.layout != 0 || m.enc != up.enc || m.n != up.n || m.k != up.k {
        return Ok(false);
    }
    ensure!(a.k == m.k && out.size() / 4 >= m.n && up.kind()? == m.kind()?);
    if g.packed_iq.contains(&u64::from(m.data)) || g.packed_iq.contains(&u64::from(up.data)) {
        if ![m, up]
            .iter()
            .all(|m| g.packed_iq.contains(&u64::from(m.data)))
        {
            return Ok(false);
        }
        packed_iq(g, m, Some(up), a, out)?;
        return Ok(true);
    }
    #[cfg(feature = "matrix-trial")]
    if let Some(kernel) = crate::resident::weights::quant::wave_pair_kernel(g, m.enc, m.k, m.n) {
        let bytes = m.enc.bytes(&[m.k as u64, m.n as u64])?;
        ensure!(bytes <= m.data.size() as u64 && bytes <= up.data.size() as u64);
        launch!(
            g,
            kernel,
            m.n / 4,
            128,
            m.data,
            up.data,
            a.data,
            out,
            m.k as u32,
            m.n as u32
        );
        return Ok(true);
    }
    #[cfg(feature = "matrix-trial")]
    if crate::resident::weights::quant::try_row(
        g,
        "pair",
        (m.enc, m.data),
        Some(up.data),
        [m.k, m.n],
        a.data,
        out,
    )? {
        return Ok(true);
    }
    #[cfg(feature = "matrix-trial")]
    if decode::project(g, m, Some(up), a.data, out, None)? {
        return Ok(true);
    }
    launch!(
        g,
        pair_kernel(m.enc)?,
        m.n,
        32,
        m.data,
        up.data,
        a.data,
        out,
        m.k as u32
    );
    Ok(true)
}

/// Produce a packed Down operand directly from one Gate and Up projection.
/// The input, output and weights must be disjoint. No temporary FP32 rows.
#[cfg(feature = "matrix-trial")]
pub fn gated16(
    g: &Gpu,
    [gate, up, down]: [Matrix; 3],
    x: Operand,
    scratch: Span,
) -> Result<Option<Operand>> {
    let (k, r, n) = (gate.k, gate.n, x.rows);
    let native = dual::select(gate.enc, n).filter(|_| g.policy.matrix.dual);
    if !(native.is_some() || g.policy.matrix.pair && gate.enc == Encoding::IQ3_XXS)
        || g.window.is_some()
        || g.capturing()
        || !g.packed_iq.is_empty()
        || x.layout != HALF
        || x.k != k
        || up.enc != gate.enc
        || up.k != k
        || up.n != r
        || down.k != r
        || !half(g, down, n)?
        || !(128..=8192).contains(&n)
        || k < 4096
        || !k.is_multiple_of(256)
        || !r.is_multiple_of(256)
        || r < 16384
        || k >= r
        || r > u32::MAX as usize
        || scratch.size() < bytes16(n, r)
        || !u64::from(scratch).is_multiple_of(16)
    {
        return Ok(None);
    }
    let a = view(g, down, scratch, n)?;
    let size = gate.enc.bytes(&[k as u64, r as u64])?;
    ensure!(size <= gate.data.size() as u64 && size <= up.data.size() as u64);
    let dst = u64::from(a.data)..u64::from(a.data) + a.data.size() as u64;
    for span in [x.data, gate.data, up.data] {
        let base = u64::from(span);
        ensure!(
            dst.end <= base || base + span.size() as u64 <= dst.start,
            "overlapping gated operand"
        );
    }
    let launch = |name: &'static CStr, groups: usize, threads: usize, first: usize| {
        g.grid(
            name,
            "gated16",
            [r / 32, groups],
            threads,
            &mut [
                gate.data.into(),
                up.data.into(),
                x.data.into(),
                a.data.into(),
                (r as u32).into(),
                (k as u32).into(),
                (n as u32).into(),
                (first as u32).into(),
            ],
        )
    };
    if let Some((kernel, width)) = native {
        launch(kernel, n.div_ceil(width), 256, 0)?;
        return Ok(Some(a));
    }
    let tail = match n % 512 {
        1..=128 => Some((c"iqd_pair_128", 128)),
        129..=192 => Some((c"iqd_pair_192", 128)),
        193..=256 => Some((c"iqd_pair_256", 128)),
        257..=384 => Some((c"iqd_pair_384", 256)),
        _ => None,
    };
    let groups = if tail.is_some() {
        n / 512
    } else {
        n.div_ceil(512)
    };
    if groups > 0 {
        launch(c"iqd_pair_512", groups, 256, 0)?;
    }
    if let Some((name, threads)) = tail {
        launch(name, 1, threads, groups * 512)?;
    }
    Ok(Some(a))
}

/// Whether a tile of `rows` takes FP16 rows.
pub(super) fn half(g: &Gpu, m: Matrix, rows: usize) -> Result<bool> {
    Ok(layout(g, m, rows)? == HALF)
}
pub fn fusable(g: &Gpu, m: Matrix, rows: usize) -> Result<bool> {
    Ok(matches!(layout(g, m, rows)?, 0..=2 | HALF))
}
pub fn second_plane(g: &Gpu, m: Matrix, rows: usize) -> Result<bool> {
    Ok(layout(g, m, rows)? == 2)
}

#[test]
#[cfg(feature = "matrix-trial")]
fn low_bit_native_operand_extents() -> Result<()> {
    use Encoding::{Q1_0, Q2_0, TQ1_0, TQ2_0};
    for (enc, block) in [(Q1_0, 128), (Q2_0, 64), (TQ1_0, 256), (TQ2_0, 256)] {
        assert_eq!(enc.block().0, block);
        for k in [block, block * 3, 256] {
            for n in [3, 64] {
                let bytes = enc.bytes(&[k as u64, n as u64])? as usize;
                let data = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x1000, bytes) };
                let m = Matrix { enc, data, k, n };
                assert!(
                    dispatch::matrix_tile(m.enc, [m.k, m.n], 128, dispatch::Schedule::Shared)
                        .is_err()
                );
                assert_eq!(operand_layout(true, m, 1)?, 0);
                assert_eq!(operand_layout(false, m, HALF_ROWS)?, 0);
                let wide = if k.is_multiple_of(256) { HALF } else { 0 };
                assert_eq!(operand_layout(true, m, HALF_ROWS)?, wide);
                let short = Matrix {
                    data: data.part(0, bytes - 1),
                    ..m
                };
                assert!(operand_layout(true, short, 1).is_err());
                assert!(operand_layout(false, Matrix { k: k - 32, ..m }, 1).is_err());
            }
            let bytes = 3 * (k / 32) * 36;
            assert!(fits(
                k,
                3,
                0,
                /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x1000, bytes) }
            ));
            assert!(!fits(
                k,
                3,
                0,
                /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x1000, bytes - 1) }
            ));
            assert!(!fits(
                k,
                3,
                1,
                /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x1000, bytes) }
            ));
        }
    }
    Ok(())
}
