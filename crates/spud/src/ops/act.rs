use super::*;
pub enum Op {
    SwiGlu(Span),
    GeGlu(Span),
    #[allow(dead_code)]
    Relu2Clamped(f32),
    Relu2TanhClamp(f32),
    Add(Span),
    Scale(f32, Option<Span>),
    LogitSoftcap(f32, f32),
}
pub fn apply(g: &Gpu, x: Span, n: usize, op: Op) -> Result<()> {
    let (mode, y, s, c) = match op {
        Op::SwiGlu(y) => (0u32, Some(y), 1., 0.),
        Op::GeGlu(y) => (1, Some(y), 1., 0.),
        Op::Relu2Clamped(c) => (2, None, 1., c),
        Op::Scale(s, y) => (3, y, s, 0.),
        Op::LogitSoftcap(s, c) => (4, None, s, c),
        Op::Relu2TanhClamp(c) => (5, None, 1., c),
        Op::Add(y) => (6, Some(y), 1., 0.),
    };
    ensure!(
        n > 0
            && n <= x.size() / 4
            && y.is_none_or(|p| p.size() >= if mode == 3 { 4 } else { n * 4 })
            && s.is_finite()
            && c.is_finite()
            && c >= 0.
    );
    launch!(
        g,
        c"op_element",
        n.div_ceil(256),
        256,
        x,
        ptr(y),
        n as u32,
        mode,
        s.to_bits(),
        c.to_bits()
    );
    Ok(())
}
pub fn pack(
    g: &Gpu,
    m: Matrix,
    rows: usize,
    gate: Span,
    up: Span,
    work: Span,
    gelu: bool,
) -> Result<linear::Operand> {
    let n = rows * m.k;
    ensure!(n <= gate.size() / 4 && n <= up.size() / 4);
    if linear::half(g, m, rows)? {
        let a = linear::view(g, m, work, rows)?;
        launch!(
            g,
            c"p16_glu_pack",
            n.div_ceil(2048),
            256,
            gate,
            up,
            a.data,
            m.k as u32,
            rows as u32,
            gelu as u32
        );
        return Ok(a);
    }
    if m.kind()? <= 2 || m.kind()? == 17 {
        apply(
            g,
            gate,
            n,
            if gelu { Op::GeGlu(up) } else { Op::SwiGlu(up) },
        )?;
        return linear::pack(g, m, gate, work, rows);
    }
    let a = linear::view(g, m, work, rows)?;
    let mode = if gelu {
        linear::Glu::Ge
    } else {
        linear::Glu::Swi
    };
    linear::glu(g, gate, up, [m.k; 2], rows, a.layout, mode, a.data)?;
    Ok(a)
}
