//! Residual streams of the hyper-connections of Qwen4 and NemoChonk.
use super::*;

/// NemoChonk's streams. Qwen4 has four.
const NEMOCHONK: usize = 3;

/// `u` of each token into its `count` streams of `n` values.
#[allow(clippy::too_many_arguments)]
fn write_streams(
    g: &Gpu,
    streams: Span,
    mix: Option<Span>,
    weights: Option<(Span, usize)>,
    u: Span,
    n: usize,
    count: usize,
    rows: usize,
) -> Result<()> {
    ensure!(
        n > 0
            && rows > 0
            && rows * n * 4 <= u.size()
            && rows * count * n * 4 <= streams.size()
            && mix.is_none_or(|m| m.size() >= count * count * 4)
            && weights.is_none_or(|(w, stride)| w.size() >= ((rows - 1) * stride + count) * 4)
    );
    let (weights, stride) = weights.unzip();
    grid!(
        g,
        c"write_streams",
        n.div_ceil(256),
        rows,
        256,
        streams,
        ptr(mix),
        ptr(weights),
        u32::try_from(stride.unwrap_or(0))?,
        u,
        u32::try_from(n)?,
        u32::try_from(count)?
    );
    Ok(())
}

pub fn broadcast(g: &Gpu, x: Span, streams: Span, n: usize, rows: usize) -> Result<()> {
    write_streams(g, streams, None, None, x, n, NEMOCHONK, rows)
}

/// The streams mixed with each other, plus `u` with one weight per stream.
pub fn write(
    g: &Gpu,
    streams: Span,
    mix: Span,
    w: Span,
    u: Span,
    n: usize,
    rows: usize,
) -> Result<()> {
    write_streams(g, streams, Some(mix), Some((w, 0)), u, n, NEMOCHONK, rows)
}

/// Adds the sublayer output `u` to Qwen4's streams. The four write gates of a
/// token follow its 256 read codes.
pub fn inject(g: &Gpu, streams: Span, code: Span, u: Span, rows: usize) -> Result<()> {
    let gates = code.floats(256, code.size() / 4 - 256);
    write_streams(g, streams, None, Some((gates, 260)), u, 2048, 4, rows)
}

/// RMSNorm of the weighted sum of each token's streams.
#[allow(clippy::too_many_arguments)]
pub fn read_norm(
    g: &Gpu,
    streams: Span,
    w: Span,
    gain: Option<Span>,
    out: Span,
    n: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    norm::weighted(g, streams, w, gain, out, n, rows, eps)
}

/// Qwen4's normalized streams, or the streams with the gain and the RMS scale
/// of each, from which the kernel repeats the normalization.
#[derive(Clone, Copy)]
pub enum Normed {
    Rows(Span),
    Scaled {
        streams: Span,
        gain: Span,
        scales: Span,
    },
}

/// The gated mean of each token's four streams, and its Q8_1 blocks in `q`.
pub fn read(
    g: &Gpu,
    x: Normed,
    gates: Span,
    out: Span,
    q: Option<Span>,
    rows: usize,
) -> Result<()> {
    let (x, gain, scales) = match x {
        Normed::Rows(x) => (x, None, None),
        Normed::Scaled {
            streams,
            gain,
            scales,
        } => {
            ensure!(gain.size() >= 8192 * 4 && scales.size() >= rows * 16);
            (streams, Some(gain), Some(scales))
        }
    };
    ensure!(
        x.size().min(gates.size()) >= rows * 8192 * 4
            && out.size() >= rows * 2048 * 4
            && q.is_none_or(|q| q.size() >= rows * 64 * 36)
    );
    let kernel = c"read_streams";
    // The profile counts reads that also pack on their own.
    let label = q.map_or_else(|| g.label(kernel), |_| "read_streams_pack");
    g.grid(
        kernel,
        label,
        [8, rows],
        256,
        &mut [
            x.into(),
            ptr(gain),
            ptr(scales),
            gates.into(),
            out.into(),
            ptr(q),
        ],
    )
}

/// The embedding of a token next to each of its `count` hidden streams.
pub fn pairs(
    g: &Gpu,
    (e, stride): (Span, usize),
    h: Span,
    out: Span,
    n: usize,
    count: usize,
    rows: usize,
) -> Result<()> {
    let streams = rows * count;
    ensure!(
        n > 0
            && streams > 0
            && ((rows - 1) * stride + n) * 4 <= e.size()
            && streams * n * 4 <= h.size().min(out.size() / 2)
    );
    grid!(
        g,
        c"pair_rows",
        n.div_ceil(256),
        streams,
        256,
        e,
        h,
        out,
        u32::try_from(n)?,
        u32::try_from(count)?,
        u32::try_from(stride)?
    );
    Ok(())
}
