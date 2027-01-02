use super::*;
mod ordered;
pub use ordered::{ordered_argmax, queue_top20};

/// Operation geometry is independent of the model and of the score ordering.
/// Workspaces may contain more than the active rows (e.g. a verifier prefix).
#[derive(Clone, Copy)]
struct Scores {
    rows: usize,
    width: usize,
}
impl Scores {
    fn new(logits: Span, rows: usize, width: usize) -> Result<Self> {
        ensure!(
            rows > 0
                && width > 0
                && width <= u32::MAX as usize / rows
                && width <= logits.size() / 4 / rows
                && u64::from(logits).is_multiple_of(4),
            "invalid score rows"
        );
        Ok(Self { rows, width })
    }
    fn bytes(self) -> usize {
        self.rows * self.width * 4
    }
    fn bytes_for(self, blocks: usize, k: usize) -> usize {
        self.rows * blocks * k * 8
    }
    fn draw(self, params: Draw, ids: Span, samples: &[f32]) -> Result<usize> {
        let k = params.top.min(self.width);
        ensure!(
            (1..=1024).contains(&k)
                && ids.size() >= self.rows * 4
                && params.temp.is_finite()
                && params.temp > 0.
                && [params.mass, params.minimum]
                    .iter()
                    .chain(samples)
                    .all(|v| (0.0..=1.).contains(v)),
            "invalid draw"
        );
        Ok(k)
    }
}

pub use crate::draw::{Draw, GREEDY};
pub fn pick(g: &Gpu, logits: Span, work: Span, id: Span, params: Draw) -> Result<u32> {
    queue(g, logits, work, id, params)?;
    let mut result = [0u32];
    id.read(&mut result)?;
    ensure!(
        (result[0] as usize) < logits.size() / 4,
        "invalid or fully masked logits"
    );
    Ok(result[0])
}

pub fn queue(g: &Gpu, logits: Span, work: Span, id: Span, params: Draw) -> Result<()> {
    let Draw {
        temp,
        top: _,
        mass,
        minimum,
        uniform,
    } = params;
    let n = logits.size() / 4;
    let scores = Scores::new(logits, 1, n)?;
    let k = scores.draw(params, id, &[uniform])?;
    let (kernel, blocks) = (c"op_top", if k == 1 { 128 } else { 16 });
    #[cfg(feature = "matrix-trial")]
    let (kernel, blocks) = {
        let parts = n.div_ceil(2048);
        // A single partition also keeps short masked rows intact. The
        // strided fallback retires winners in the disposable logits.
        if (parts == 1
            || ((g.policy.decode.sample || g.policy.matrix.sample) && (16..=128).contains(&parts)))
            && (2..=20).contains(&k)
            && work.size() >= 8 * parts * k
        {
            (c"op_top_decode", parts)
        } else {
            (kernel, blocks)
        }
    };
    ensure!(work.size() >= scores.bytes_for(blocks, k));
    #[cfg(feature = "matrix-trial")]
    if g.policy.decode.greedy
        && k == 1
        && temp == 1.
        && n.is_multiple_of(4)
        && n <= 262144
        && work.size() >= n.div_ceil(1024) * 8
        && u64::from(work).is_multiple_of(8)
    {
        let parts = n.div_ceil(1024);
        launch!(g, c"dec_greedy_top", parts, 256, logits, work, n as u32);
        launch!(g, c"dec_greedy_id", 1, 256, work, id, parts as u32);
        return Ok(());
    }
    launch!(
        g,
        kernel,
        blocks,
        256,
        logits,
        work,
        n as u32,
        k as u32,
        temp.to_bits()
    );
    launch!(
        g,
        c"op_draw",
        1,
        256,
        work,
        id,
        blocks as u32,
        k as u32,
        mass.to_bits(),
        minimum.to_bits(),
        uniform.to_bits()
    );
    Ok(())
}

/// Queue the entire verification window without advancing the sampler.
/// Each draw already belongs to an absolute output position. Mixed draw
/// settings and small scratch buffers retain the per-row path.
pub fn verify(g: &Gpu, logits: Span, work: Span, ids: Span, draws: &[Draw]) -> Result<()> {
    let rows = draws.len();
    ensure!((1..=9).contains(&rows) && logits.size().is_multiple_of(rows * 4));
    let width = logits.size() / (rows * 4);
    let scores = Scores::new(logits, rows, width)?;
    let p = draws[0];
    let same = draws
        .iter()
        .all(|d| d.temp == p.temp && d.top == p.top && d.mass == p.mass && d.minimum == p.minimum);
    ensure!(ids.size() >= rows * 4);
    if same && rows > 1 && width <= 262144 && cfg!(feature = "matrix-trial") {
        #[cfg(feature = "matrix-trial")]
        if p.top == 1
            && p.temp == 1.
            && width.is_multiple_of(4)
            && work.size() >= scores.bytes_for(width.div_ceil(1024), 1)
            && u64::from(work).is_multiple_of(8)
        {
            let parts = width.div_ceil(1024);
            let mut uniforms = [0.; 9];
            for (u, draw) in uniforms.iter_mut().zip(draws) {
                *u = draw.uniform;
            }
            scores.draw(p, ids, &uniforms)?;
            grid!(
                g,
                c"dec_greedy_top",
                parts,
                rows,
                256,
                logits,
                work,
                width as u32
            );
            launch!(g, c"dec_greedy_id", rows, 256, work, ids, parts as u32);
            return Ok(());
        }
        if rows <= 8 && p.top <= 20 && work.size() >= scores.bytes_for(width.div_ceil(2048), p.top)
        {
            let mut uniforms = [0.; 8];
            for (u, draw) in uniforms.iter_mut().zip(draws) {
                *u = draw.uniform;
            }
            return draw_rows::<true>(g, logits, work, ids, rows, p, uniforms);
        }
    }
    for (i, &d) in draws.iter().enumerate() {
        queue(
            g,
            logits.floats(i * width, width),
            work,
            ids.floats(i, 1),
            d,
        )?;
    }
    Ok(())
}

pub fn penalties(
    g: &Gpu,
    logits: Span,
    work: Span,
    history: &[u32],
    freq: f32,
    presence: f32,
) -> Result<()> {
    if history.is_empty() || (freq == 0. && presence == 0.) {
        return Ok(());
    }
    ensure!(freq.is_finite() && presence.is_finite());
    let mut counts = std::collections::BTreeMap::<u32, u32>::new();
    for &id in history {
        ensure!((id as usize) < logits.size() / 4);
        *counts.entry(id).or_default() += 1;
    }
    let pairs = counts
        .into_iter()
        .flat_map(|(i, n)| [i, n])
        .collect::<Vec<_>>();
    ensure!(work.size() >= 8);
    for chunk in pairs.chunks(work.size() / 8 * 2) {
        work.upload(chunk)?;
        let n = chunk.len() / 2;
        launch!(
            g,
            c"op_penalty",
            n.div_ceil(256),
            256,
            logits,
            work,
            n as u32,
            freq.to_bits(),
            presence.to_bits()
        );
    }
    Ok(())
}

// Rows are target predictions sharing a vocabulary and distribution
// settings. Each potential accepted prefix has an independent uniform.
pub(crate) fn queue_rows(
    g: &Gpu,
    logits: Span,
    work: Span,
    ids: Span,
    rows: usize,
    params: Draw,
    uniforms: [f32; 8],
) -> Result<()> {
    draw_rows::<false>(g, logits, work, ids, rows, params, uniforms)
}

// Direct targets permit -inf masks. The original Qwen4 verifier
// deliberately rejects nonfinite inputs, so keep its validation policy.
fn draw_rows<const MASKED: bool>(
    g: &Gpu,
    logits: Span,
    work: Span,
    ids: Span,
    rows: usize,
    params: Draw,
    uniforms: [f32; 8],
) -> Result<()> {
    ensure!((1..=8).contains(&rows) && logits.size().is_multiple_of(rows * 4));
    let n = logits.size() / (rows * 4);
    let blocks = n.div_ceil(2048);
    let scores = Scores::new(logits, rows, n)?;
    let k = scores.draw(params, ids, &uniforms)?;
    ensure!((1..=128).contains(&blocks) && work.size() >= scores.bytes_for(blocks, k));
    grid!(
        g,
        if MASKED {
            c"op_top_decode"
        } else {
            c"op_top_rows"
        },
        blocks,
        rows,
        256,
        logits,
        work,
        n as u32,
        k as u32,
        params.temp.to_bits()
    );
    let [a, b, c, d, e, f, u, h] = uniforms.map(f32::to_bits);
    launch!(
        g,
        c"op_draw_rows",
        rows,
        256,
        work,
        ids,
        blocks as u32,
        k as u32,
        params.mass.to_bits(),
        params.minimum.to_bits(),
        a,
        b,
        c,
        d,
        e,
        f,
        u,
        h
    );
    Ok(())
}

#[test]
fn score_batches_check_geometry_and_prefix_storage() -> Result<()> {
    let src = /* SAFETY: layout test only. */ unsafe { Span::from_addr(16, 8 * 262144 * 4) };
    let out = /* SAFETY: layout test only. */ unsafe { Span::from_addr(64, 8 * 4) };
    for width in [1, 19, 20, 1025, 248320, 262144] {
        let x = Scores::new(src, 8, width)?;
        assert_eq!(x.bytes(), 8 * width * 4);
        assert_eq!(
            x.draw(Draw { top: 20, ..GREEDY }, out, &[0.5; 8])?,
            width.min(20)
        );
        assert!(x.draw(GREEDY, out.part(0, 28), &[0.; 8]).is_err());
        assert!(x.draw(GREEDY, out, &[f32::NAN]).is_err());
    }
    for (n, width) in [(0, 1), (1, 0), (8, 262145), (usize::MAX, 4)] {
        assert!(Scores::new(src, n, width).is_err());
    }
    assert!(Scores::new(src.part(1, 16), 1, 4).is_err());
    Ok(())
}
