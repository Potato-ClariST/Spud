/// Only ordinary long prompts on the ordered compute stream are eligible.
pub fn share_enabled(g: &Gpu, rows: usize) -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    rows >= HALF_ROWS
        && g.policy.prompt16
        && g.window.is_none()
        && !g.capturing()
        && g.packed_iq.is_empty()
        && *ENABLED.get_or_init(|| std::env::var_os("SPUD_SHARED_REUSE").is_some_and(|s| s == "1"))
}

fn distinct(a: Span, b: Span) -> bool {
    let (x, y) = (u64::from(a), u64::from(b));
    if x <= y {
        y - x >= a.size() as u64
    } else {
        x - y >= b.size() as u64
    }
}

/// Return a packed operand for one source and one local projection group.
/// Never retain it across another use of work, a layer or a request.
pub fn shared_prompt(
    g: &Gpu,
    rows: usize,
    [x, work]: [Span; 2],
    parts: &[(Matrix, Span)],
    writes: &[Span],
) -> Result<Option<Operand>> {
    if parts.len() < 2 || !share_enabled(g, rows) || !distinct(x, work) {
        return Ok(None);
    }
    let first = parts[0].0;
    if writes.iter().any(|&w| !distinct(w, x) || !distinct(w, work)) {
        return Ok(None);
    }
    for (i, &(m, out)) in parts.iter().enumerate() {
        if m.k != first.k
            || layout(g, m, rows)? != HALF
            || !distinct(out, x)
            || !distinct(out, work)
            || writes.iter().any(|&w| !distinct(out, w))
            || parts[..i].iter().any(|&(_, prev)| !distinct(prev, out))
        {
            return Ok(None);
        }
    }
    Ok(Some(pack(g, first, x, work, rows)?))
}
