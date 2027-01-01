//! Speculative-ready Gated DeltaProduct (GDP, Householder rank r=3) operators.
use super::*;

pub const DK: usize = 128;
pub const DV: usize = 64;
pub const R: usize = 3;

#[derive(Clone, Copy)]
pub struct State {
    pub live_s: Span,
    pub next_s: Span,
    pub live_conv: Span,
    pub next_conv: Span,
    pub s_floats: usize,
    pub conv_floats: usize,
}

impl State {
    pub fn byte_offsets(&self) -> (usize, usize) {
        (self.s_floats * 4, self.conv_floats * 4)
    }
}

pub struct Buffers {
    pub q_conv: Span,
    pub k_conv: Span,
    pub v_conv: Span,
    pub g: Span,
    pub beta: Span,
    pub raw_out: Span,
}

#[allow(clippy::too_many_arguments)]
pub fn conv_prep(
    g: &Gpu,
    q_in: Span,
    k_in: Span,
    v_in: Span,
    state: State,
    conv_w: Span,
    buf: &Buffers,
    heads: usize,
    rows: usize,
) -> Result<()> {
    let d_total = heads * DK;
    let c = heads * (DK + R * (DK + DV));
    ensure!(
        heads > 0
            && rows > 0
            && conv_w.size() >= c * 4 * 4
            && state.live_conv.size() >= 3 * c * 4
            && state.next_conv.size() >= 3 * c * 4
            && rows * d_total * 4 <= q_in.size().min(buf.q_conv.size())
            && rows * R * d_total * 4 <= k_in.size().min(buf.k_conv.size())
            && rows * R * heads * DV * 4 <= v_in.size().min(buf.v_conv.size())
    );
    grid!(
        g,
        c"op_gdp_conv",
        heads,
        rows,
        128,
        q_in,
        k_in,
        v_in,
        state.live_conv,
        conv_w,
        state.next_conv,
        buf.q_conv,
        buf.k_conv,
        buf.v_conv,
        heads as u32,
        rows as u32,
        u32::from(
            state.next_s.size() >= rows * state.s_floats * 4
                && state.next_conv.size() >= rows * state.conv_floats * 4
                && rows > 1
        )
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn gates(
    g: &Gpu,
    alpha: Span,
    dt_bias: Span,
    ssm_a: Span,
    beta_in: Span,
    g_out: Span,
    beta_out: Span,
    heads: usize,
    rows: usize,
    decay_min: f32,
) -> Result<()> {
    ensure!(
        heads > 0
            && rows > 0
            && decay_min.is_finite()
            && decay_min <= 0.
            && dt_bias.size() >= heads * 4
            && ssm_a.size() >= heads * 4
            && rows * heads * 4 <= alpha.size().min(g_out.size())
            && rows * R * heads * 4 <= beta_in.size().min(beta_out.size())
    );
    let blocks = (rows * R * heads).div_ceil(256);
    launch!(
        g,
        c"op_gdp_gates",
        blocks,
        256,
        alpha,
        dt_bias,
        ssm_a,
        beta_in,
        g_out,
        beta_out,
        heads as u32,
        rows as u32,
        decay_min.to_bits()
    );
    Ok(())
}

pub fn scan(g: &Gpu, state: State, buf: &Buffers, heads: usize, rows: usize) -> Result<()> {
    ensure!(
        heads > 0
            && rows > 0
            && state.s_floats == heads * DK * DV
            && state.live_s.size() >= state.s_floats * 4
            && state.next_s.size() >= state.s_floats * 4
            && rows * heads * DV * 4 <= buf.raw_out.size()
    );
    launch!(
        g,
        c"op_gdp_scan",
        heads,
        128,
        state.live_s,
        state.next_s,
        buf.q_conv,
        buf.k_conv,
        buf.v_conv,
        buf.g,
        buf.beta,
        buf.raw_out,
        heads as u32,
        rows as u32,
        u32::from(
            state.next_s.size() >= rows * state.s_floats * 4
                && state.next_conv.size() >= rows * state.conv_floats * 4
                && rows > 1
        )
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn out_norm(
    g: &Gpu,
    raw: Span,
    gate: Span,
    norm_w: Span,
    out: Span,
    heads: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        heads > 0
            && rows > 0
            && eps.is_finite()
            && eps > 0.
            && norm_w.size() >= heads * DV * 4
            && rows * heads * DV * 4 <= raw.size().min(gate.size()).min(out.size())
    );
    grid!(
        g,
        c"op_gdp_out_norm",
        heads,
        rows,
        64,
        raw,
        gate,
        norm_w,
        out,
        heads as u32,
        eps.to_bits()
    );
    Ok(())
}

pub fn descriptors(table: Span, states: &[State]) -> Result<()> {
    let mut words = Vec::with_capacity(states.len() * 5);
    for s in states {
        ensure!(
            u32::try_from(s.s_floats).is_ok()
                && u32::try_from(s.conv_floats).is_ok()
                && s.s_floats > 0
                && s.conv_floats > 0
        );
        words.extend([
            u64::from(s.live_s),
            u64::from(s.next_s),
            u64::from(s.live_conv),
            u64::from(s.next_conv),
            (s.s_floats as u64) | ((s.conv_floats as u64) << 32),
        ]);
    }
    table.upload(&words)
}

#[cfg(test)]
pub fn commit(g: &Gpu, table: Span, count: usize) -> Result<()> {
    commit_version(g, table, count, 0)
}
pub fn commit_version(g: &Gpu, table: Span, count: usize, version: usize) -> Result<()> {
    ensure!(count > 0 && table.size() >= count * 40 && version < 5);
    grid!(g, c"op_gdp_commit", 128, count, 256, table, version as u32);
    Ok(())
}
