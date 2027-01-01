//! Dispatch independent projections sharing one layout-0 Q8_1 row.
//! A small grid can ride alongside a wide one without a new packed tensor.
use super::*;

fn accepts([a, b, c]: [Matrix; 3], extra: Option<Matrix>, k: usize) -> bool {
    use Encoding::*;
    [a.enc, b.enc, c.enc] == [IQ2_S, IQ2_S, Q4_K]
        && k >= 4096
        && k.is_multiple_of(256)
        && a.n >= 4096
        && b.n <= a.n / 4
        && c.n <= a.n / 4
        && extra.is_none_or(|m| m.enc == IQ3_XXS)
        && [a, b, c]
            .into_iter()
            .chain(extra)
            .all(|m| m.k == k && m.n > 0 && m.n.is_multiple_of(4) && m.n <= (u32::MAX as usize) / k)
}

/// Return the number of outputs actually produced. The caller owns disjoint
/// output rows and can use the normal dispatch for any remaining projection.
pub fn bundle(
    g: &Gpu,
    x: Operand,
    projections: [(Matrix, Span); 3],
    extra: Option<(Matrix, Span)>,
) -> Result<usize> {
    let policy = &g.policy.matrix;
    if policy.bundle == 0
        || !policy.dot
        || x.layout != 0
        || x.rows != 1
        || g.capturing()
        || g.window.is_some()
        || !g.packed_iq.is_empty()
    {
        return Ok(0);
    }
    let extra = extra.filter(|(m, _)| policy.bundle == 4 && m.enc == Encoding::IQ3_XXS);
    if !accepts(projections.map(|(m, _)| m), extra.map(|(m, _)| m), x.k) {
        return Ok(0);
    }
    let mut rows = 0;
    for (m, y) in projections.into_iter().chain(extra) {
        m.kind()?;
        ensure!(y.size() >= m.n * 4 && u64::from(y).is_multiple_of(4));
        rows += m.n;
    }
    let [(a, ya), (b, yb), (c, yc)] = projections;
    let name = if extra.is_some() {
        c"sp_bundle_iq2s_q4_iq3"
    } else {
        c"sp_bundle_iq2s_q4"
    };
    launch!(
        g,
        name,
        rows / 4,
        128,
        x.data,
        x.k as u32,
        a.data,
        ya,
        a.n as u32,
        b.data,
        yb,
        b.n as u32,
        c.data,
        yc,
        c.n as u32,
        ptr(extra.map(|(m, _)| m.data)),
        ptr(extra.map(|(_, y)| y))
    );
    Ok(3 + usize::from(extra.is_some()))
}

#[test]
fn bundle_guard_checks_actual_encodings_and_bounds() {
    use Encoding::*;
    let matrix = |enc, n| Matrix {
        enc,
        k: 6656,
        n,
        data: /* SAFETY: retained expert slab or synthetic range in layout tests. */ unsafe { Span::from_addr(16, 32) },
    };
    let mut rows = [matrix(IQ2_S, 4096), matrix(IQ2_S, 256), matrix(Q4_K, 256)];
    assert!(accepts(rows, Some(matrix(IQ3_XXS, 4096)), 6656));
    assert!(!accepts(rows, Some(matrix(Q5_K, 4096)), 6656));
    assert!(!accepts(rows, None, 4096));
    rows[1].n = 255;
    assert!(!accepts(rows, None, 6656));
    rows[1] = matrix(IQ3_S, 256);
    assert!(!accepts(rows, None, 6656));
}
