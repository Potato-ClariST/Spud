//! Reductions that return IDs or a sorted list without drawing a token.
use super::*;

/// A sorted list of 20 (value, ID) pairs per row, for host sampling.
/// Zeros tie numerically. A nonfinite logit invalidates the entire row.
pub fn queue_top20(
    g: &Gpu,
    logits: Span,
    scratch: Span,
    dst: Span,
    rows: usize,
    count: usize,
    temp: f32,
) -> Result<()> {
    let scores = Scores::new(logits, rows, count)?;
    ensure!(rows <= 8 && count <= 256 * 1024 && temp.is_finite() && temp > 0.);
    let stripes = count.div_ceil(1024);
    let input = scores.bytes();
    let bytes = scores.bytes_for(stripes, 20);
    let output = scores.bytes_for(1, 20);
    ensure!(
        scratch.size() >= bytes
            && dst.size() >= output
            && u64::from(scratch).is_multiple_of(8)
            && u64::from(dst).is_multiple_of(4),
        "invalid top-20 workspace"
    );
    let separate = |a: Span, n: usize, b: Span, m: usize| {
        let (a, b) = (u64::from(a), u64::from(b));
        if a <= b {
            b - a >= n as u64
        } else {
            a - b >= m as u64
        }
    };
    ensure!(
        separate(logits, input, scratch, bytes)
            && separate(logits, input, dst, output)
            && separate(scratch, bytes, dst, output),
        "overlapping top-20 workspace"
    );
    grid!(
        g,
        c"sample_top20_parts",
        stripes,
        rows,
        256,
        logits,
        count as u32,
        temp.to_bits(),
        scratch
    );
    launch!(
        g,
        c"sample_top20_merge",
        rows,
        256,
        scratch,
        count as u32,
        dst
    );
    Ok(())
}

/// Vectorized argmax in IEEE total order, with strict rejection of nonfinite
/// rows. The output buffer may include space for a two-stage reduction.
pub fn ordered_argmax(g: &Gpu, logits: Span, dst: Span, rows: usize, width: usize) -> Result<()> {
    let scores = Scores::new(logits, rows, width)?;
    ensure!(
        u64::from(logits).is_multiple_of(16)
            && width.is_multiple_of(4)
            && u64::from(dst).is_multiple_of(4)
            && dst.size() >= rows * 4
    );
    // Leave IDs and scratch disjoint so the final waves can finish in any order.
    const PARTS: usize = 128;
    if rows > 1 && dst.size() >= scores.bytes_for(1 + PARTS, 1) && u64::from(dst).is_multiple_of(8)
    {
        let partial = dst.part(rows * 8, scores.bytes_for(PARTS, 1));
        grid!(
            g,
            c"window_argmax_parts",
            PARTS,
            rows,
            256,
            logits,
            (width / 4) as u32,
            partial
        );
        launch!(
            g,
            c"window_argmax_merge",
            rows,
            32,
            partial,
            dst,
            PARTS as u32
        );
        return Ok(());
    }
    launch!(
        g,
        c"decode_argmax",
        rows,
        1024,
        logits,
        (width / 4) as u32,
        dst
    );
    Ok(())
}
