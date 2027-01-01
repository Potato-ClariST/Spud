//! Native GGML blocks throughout. The activation workspace is disjoint from
//! all live graph buffers and reused in submission order on the compute stream.
use super::*;
use crate::resident::operators::linear;

fn pack(
    g: &Gpu,
    x: Span,
    pitch: usize,
    k: usize,
    n: usize,
    layout: u32,
    routes: Option<Span>,
) -> Result<Span> {
    let q = g.quant.context("missing Q8_1 workspace")?;
    pack_into(g, x, (pitch, k), n, layout, routes, q)
}

fn pack_into(
    g: &Gpu,
    x: Span,
    (pitch, k): (usize, usize),
    n: usize,
    layout: u32,
    routes: Option<Span>,
    q: Span,
) -> Result<Span> {
    // Native rows need complete 32-element waves only. Keep the previous
    // 256-column constraint for transposed operands.
    ensure!(k.is_multiple_of(if layout == 0 { 32 } else { 256 }));
    // blocks checks the native extent or the transposed 64-row guard.
    linear::blocks(g, x, pitch, k, n, layout, routes, q)?;
    Ok(q)
}

fn pack_reference(
    g: &Gpu,
    x: Span,
    (pitch, k): (usize, usize),
    n: usize,
    layout: u32,
    enc: Encoding,
    routes: Option<Span>,
) -> Result<Span> {
    let q = g.quant.context("missing activation workspace")?;
    pack_with(
        c"pack_reference",
        g,
        x,
        (pitch, k),
        n,
        layout,
        enc,
        routes,
        q,
    )
}

// The CPU dots of 256-value blocks share one activation scale per block.
// Encodings of 32-value blocks use one per 32 values.
fn superblock(enc: Encoding) -> bool {
    enc.block().0 == 256
}

/// Bytes of one prompt tile's tokens packed once by `pack_tokens`.
pub fn token_bytes(tokens: usize) -> usize {
    (tokens + 64) * (2048 / 32) * 36
}

/// Pack once per token for the gate, preserving its scales and rounding.
/// All transposed layouts share the same 144-byte gather. Row-major
/// operands are packed per pair instead.
pub fn pack_tokens(g: &Gpu, layout: ExpertLayout, x: Span, dst: Span) -> Result<Option<Span>> {
    let tokens = x.size() / (2048 * 4);
    if experts16(g, tokens) && dst.size() >= bytes16(tokens, 2048) {
        let dst = dst.part(0, bytes16(tokens, 2048));
        return pack_pairs16(g, x, 2048, 2048, tokens, dst).map(Some);
    }
    let kernels = layout.kernels(g.expert_kernels(tokens))?;
    let operand = dense_layout(kernels.gate.0, false);
    if operand == 0 || dst.size() < token_bytes(tokens) {
        return Ok(None);
    }
    let dst = dst.part(0, token_bytes(tokens));
    if !kernels.aligned() {
        return pack_into(g, x, (2048, 2048), tokens, operand, None, dst).map(Some);
    }
    pack_with(
        c"pack_reference",
        g,
        x,
        (2048, 2048),
        tokens,
        1,
        IQ4_XS,
        None,
        dst,
    )?;
    Ok(Some(dst))
}

/// The transposed blocks for `n` routed pairs, copied from the
/// tile's tokens packed by `pack_tokens`.
fn gather_tokens(g: &Gpu, packed: Span, tokens: usize, pairs: Span, n: usize) -> Result<Span> {
    let q = g.quant.context("missing activation workspace")?;
    ensure!(q.size() >= token_bytes(n) && packed.size() >= token_bytes(tokens));
    ensure!(pairs.size() >= n * 4);
    g.grid(
        c"gather_d4",
        "gather_d4",
        [(9 * n).div_ceil(128), 2048 / 128],
        128,
        &mut [
            packed.into(),
            q.into(),
            pairs.into(),
            u32::try_from(tokens)?.into(),
            u32::try_from(n)?.into(),
        ],
    )?;
    Ok(q)
}

fn pack_swiglu_q8(g: &Gpu, gate: Span, up: Span, n: usize, layout: u32) -> Result<Span> {
    let q = g.quant.context("missing Q8_1 workspace")?;
    ensure!(q.size() >= (n + 64) * 16 * 36);
    let mode = linear::Glu::Fp32;
    linear::glu(g, gate, up, [512; 2], n, layout, mode, q)?;
    Ok(q)
}

// SwiGLU and the down projection's Q8_1 blocks in one pass, for prompt
// expert rows of 512. Equal to `swiglu` followed by `pack_reference`.
fn pack_swiglu(
    g: &Gpu,
    gate: Span,
    up: Span,
    n: usize,
    layout: u32,
    enc: Encoding,
) -> Result<Span> {
    let q = g.quant.context("missing activation workspace")?;
    let k = 512;
    ensure!(q.size() >= (n + 64) * (k / 32) * 36);
    ensure!(gate.size() >= n * k * 4 && up.size() >= n * k * 4);
    ensure!(u64::from(gate).is_multiple_of(16) && u64::from(up).is_multiple_of(16));
    g.grid(
        c"pack_swiglu",
        "pack_swiglu",
        [(n * k / 256).div_ceil(8), 1],
        256,
        &mut [
            gate.into(),
            up.into(),
            q.into(),
            u32::try_from(k)?.into(),
            layout.into(),
            u32::try_from(n + 64)?.into(),
            u32::from(superblock(enc)).into(),
            u32::try_from(n)?.into(),
        ],
    )?;
    Ok(q)
}

// `pack_reference` reads eight values per lane as two aligned float4 loads.
// `pack_lanes` reads one value per lane and is kept as its test oracle.
#[allow(clippy::too_many_arguments)]
fn pack_with(
    kernel: &'static CStr,
    g: &Gpu,
    x: Span,
    (pitch, k): (usize, usize),
    n: usize,
    layout: u32,
    enc: Encoding,
    routes: Option<Span>,
    q: Span,
) -> Result<Span> {
    ensure!(k.is_multiple_of(256) && q.size() >= (n + 64) * (k / 32) * 36);
    let lanes = kernel == c"pack_lanes";
    ensure!(lanes || (pitch.is_multiple_of(4) && u64::from(x).is_multiple_of(16)));
    for start in (0..n).step_by(32768) {
        let rows = (n - start).min(32768);
        let dims = if lanes {
            [k / 256, rows]
        } else {
            [(rows * k / 256).div_ceil(8), 1]
        };
        let mut args = [
            x.into(),
            q.into(),
            u32::try_from(k)?.into(),
            u32::try_from(pitch)?.into(),
            layout.into(),
            u32::try_from(n + 64)?.into(),
            u32::from(superblock(enc)).into(),
            crate::resident::gpu::Argument::Buffer(routes.map_or(0, u64::from)),
            u32::try_from(start)?.into(),
            u32::try_from(rows)?.into(),
        ];
        let used = args.len() - usize::from(lanes);
        g.grid(kernel, g.label(kernel), dims, 256, &mut args[..used])?;
    }
    Ok(q)
}

mod dense;
#[cfg(feature = "matrix-trial")]
mod matrix_trial;
#[cfg(feature = "matrix-trial")]
pub(in crate::resident) use matrix_trial::{MatrixTrial, defaults::MoeSchedule, try_row};
#[cfg(feature = "wmma-trial")]
mod window_trial;
#[cfg(feature = "wmma-trial")]
pub(in crate::resident) use window_trial::WindowTrial;
mod experts;
#[cfg(feature = "dflash-eval")]
mod flash;
mod hc;
use crate::resident::operators::dispatch as kernels;
pub(in crate::resident) use hc::{Hc, hc_code};
mod shared_prompt;
mod shortlist;
pub use experts::*;
#[cfg(feature = "matrix-trial")]
pub(in crate::resident) use kernels::wave_pair_kernel;
use kernels::*;
pub(in crate::resident) use kernels::{native_low_bits, plain, slot_kernels};
pub(in crate::resident) use shortlist::*;
mod decode;
mod prompt;
mod prompt16;
pub use decode::{DeviceExperts, decode_experts};
use prompt16::*;
pub use prompt16::{ROWS as HALF_ROWS, bytes16, half_tokens, pack16, whole16};
mod draft;
#[cfg(test)]
pub(in crate::resident) use draft::draft_experts;
pub(crate) use prompt::descriptors;
#[cfg(test)]
pub use prompt::experts;
pub use prompt::{Routes, Table, experts_for, experts_packed};

#[cfg(all(test, feature = "replay"))]
mod replay;

#[cfg(test)]
mod tests;
