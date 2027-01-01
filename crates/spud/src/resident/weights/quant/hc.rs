use super::*;
use crate::resident::gpu::Argument;

/// Fixed projection keys for the three Qwen4 hyper-connections, including
/// the normalized MTP names. Avoid string formatting in the decode loop.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::resident) enum Hc {
    Attention,
    Ffn,
    Output,
}
impl Hc {
    pub(in crate::resident) fn weights(self) -> [&'static str; 3] {
        match self {
            Self::Attention => [
                "hc_attn_norm.weight",
                "hc_attn_down_inject.weight",
                "hc_attn_up.weight",
            ],
            Self::Ffn => [
                "hc_ffn_norm.weight",
                "hc_ffn_down_inject.weight",
                "hc_ffn_up.weight",
            ],
            Self::Output => [
                "output_hc_norm.weight",
                "output_hc_down.weight",
                "output_hc_up.weight",
            ],
        }
    }
}

/// Normalizes the four streams of each token into Q8_1 blocks of 8,192 values
/// and leaves the RMS scale of every stream in `scales`. With `inject` as
/// `(code, values)`, first adds the values to the streams as `hc::inject` does.
pub(in crate::resident) fn norm_pack(
    g: &Gpu,
    (streams, gain, scales): (Span, Span, Span),
    inject: Option<(Span, Span)>,
    q: Span,
    layout: u32,
    n: usize,
) -> Result<()> {
    ensure!(streams.size() >= n * 8192 * 4 && scales.size() >= n * 4 * 4);
    ensure!(gain.size() >= 8192 * 4);
    if let Some((code, values)) = inject {
        ensure!(code.size() >= n * 260 * 4 && values.size() >= n * 2048 * 4);
        ensure!(u64::from(values).is_multiple_of(16));
    }
    ensure!(
        [streams, gain]
            .iter()
            .all(|&s| u64::from(s).is_multiple_of(16))
    );
    let (code, values) = inject.unzip();
    let ptr = |s: Option<Span>| Argument::Buffer(s.map_or(0, u64::from));
    launch!(
        g,
        if layout == 1 {
            c"norm_pack_prompt"
        } else {
            c"norm_pack"
        },
        n * 4,
        256,
        streams,
        ptr(code),
        ptr(values),
        gain,
        scales,
        q,
        2048u32,
        layout,
        u32::try_from(n + 64)?
    );
    Ok(())
}

/// The activation of each token's 256 read codes, in place or as the blocks of
/// an up projection of `enc`. Four write gates follow them if `write`.
pub(in crate::resident) fn hc_code(
    g: &Gpu,
    code: Span,
    write: bool,
    packed: Option<(Span, Encoding)>,
    n: usize,
) -> Result<()> {
    let (q, enc) = packed.unzip();
    let kernel = c"hc_code";
    let label = q.map_or_else(|| g.label(kernel), |_| "hc_code_pack");
    g.launch_named(
        kernel,
        label,
        n,
        256,
        &mut [
            code.into(),
            u32::from(write).into(),
            Argument::Buffer(q.map_or(0, u64::from)),
            u32::from(enc == Some(Q6_K)).into(),
        ],
    )
}

pub(super) fn hc_code_prompt(g: &Gpu, code: Span, write: bool, n: usize) -> Result<Span> {
    let q = g.quant.context("missing activation workspace")?;
    ensure!(code.size() >= n * (256 + 4 * usize::from(write)) * 4);
    ensure!(q.size() >= (n + 64) * 8 * 36);
    launch!(
        g,
        c"hc_code_prompt",
        n,
        256,
        code,
        u32::from(write),
        q,
        u32::try_from(n + 64)?
    );
    Ok(q)
}

impl Matrix {
    /// Prompt Q8_0 projections of a token's 8,192 hyper-connection values.
    /// Returns false, launching nothing, when this matrix has no fused
    /// path. Otherwise `scales` receives each stream row's RMS scale for
    /// `hc::Normed`, and the normalized rows are not stored.
    pub(in crate::resident) fn norm_dense(
        &self,
        g: &Gpu,
        (streams, gain, scales): (Span, Span, Span),
        inject: Option<(Span, Span)>,
        y: Span,
        n: usize,
    ) -> Result<bool> {
        let quant = matches!(self.blocks, Some(BlockKernel::Quant));
        if !(quant && self.enc == Q8_0 && self.cols == 8192 && n > 1 && g.window.is_none()) {
            return Ok(false);
        }
        let q = g.quant.context("missing activation workspace")?;
        ensure!(q.size() >= (n + 64) * (8192 / 32) * 36 && y.size() >= n * self.rows * 4);
        norm_pack(g, (streams, gain, scales), inject, q, 1, n)?;
        self.mmq(g, q, y, n)?;
        Ok(true)
    }
}

impl Layer {
    /// Consume projected gates directly when norm_pack_prompt produced
    /// scales. Both output layouts keep the existing code and write gates.
    pub(in crate::resident) fn prompt_hc_read(
        &self,
        g: &Gpu,
        sub: Hc,
        code: Span,
        (streams, scales): (Span, Span),
        dst: Span,
        n: usize,
    ) -> Result<bool> {
        let [gain, _, up] = sub.weights();
        let m = &self.device[up];
        if !matches!(m.blocks, Some(BlockKernel::Quant))
            || (m.cols, m.rows) != (256, 8192)
            || !matches!(m.enc, Q6_K | Q8_0)
            || (m.enc == Q6_K && !m.wide16(g, n))
        {
            return Ok(false);
        }
        let gain = self.get(gain);
        let write = sub != Hc::Output;
        let pitch = if write { 260 } else { 256 };
        ensure!(g.window.is_none() && n >= 128 && g.policy.prompt16);
        ensure!(streams.size() >= n * 8192 * 4 && gain.size() >= 8192 * 4);
        ensure!(scales.size() >= n * 4 * 4 && dst.size() >= n * 2048 * 4);
        ensure!(code.size() >= n * pitch * 4 && m.data.size() as u64 >= m.enc.bytes(&[256, 8192])?);
        let (kernel, q) = if m.enc == Q6_K {
            hc_code(g, code, write, None, n)?;
            let q = g.quant.context("missing FP16 gate workspace")?;
            (c"prompt_hc_q6", pack16(g, code, pitch, 256, n, q)?)
        } else {
            let q = hc_code_prompt(g, code, write, n)?;
            let kernel = c"prompt_hc_q8";
            #[cfg(feature = "matrix-trial")]
            let kernel = g.prompt_kernel(kernel, n, &[q]);
            (kernel, q)
        };
        grid!(
            g,
            kernel,
            128,
            n.div_ceil(128),
            256,
            m.data,
            q,
            streams,
            gain,
            scales,
            dst,
            u32::try_from(n)?
        );
        Ok(true)
    }

    pub(in crate::resident) fn prompt_hc_up(
        &self,
        g: &Gpu,
        sub: Hc,
        code: Span,
        gates: Span,
        n: usize,
    ) -> Result<bool> {
        let up = &self.device[sub.weights()[2]];
        if !matches!(up.blocks, Some(BlockKernel::Quant))
            || (up.enc, up.cols, up.rows) != (Q8_0, 256, 8192)
        {
            return Ok(false);
        }
        ensure!(g.window.is_none() && n > 1 && gates.size() >= n * 8192 * 4);
        let q = hc_code_prompt(g, code, sub != Hc::Output, n)?;
        up.mmq(g, q, gates, n)?;
        Ok(true)
    }

    /// Use the Q8_1 blocks produced by read_streams for projections that
    /// already consumed this layout. BF16 and other layouts still read x.
    pub fn project_input(
        &self,
        g: &Gpu,
        name: &str,
        x: Span,
        y: Span,
        n: usize,
        packed: Option<Span>,
    ) -> Result<()> {
        if let Some(q) = packed {
            let m = &self.device[name];
            ensure!(m.cols == 2048);
            if matches!(m.blocks, Some(BlockKernel::Quant)) {
                return m.packed_mv(g, q, y, n);
            }
        }
        self.mm(g, name, x, y, n)
    }

    /// Both attention and the Delta scan can write 4096 packed columns
    /// in place of FP32 rows followed by a separate pack16 pass.
    pub fn output_projection16(&self, g: &Gpu, name: &str, n: usize) -> Option<&Matrix> {
        let m = &self.device[name];
        (m.cols == 4096 && m.rows == 2048 && m.wide16(g, n)).then_some(m)
    }

    pub fn decode_delta_output(&self, g: &Gpu, y: Span, z: Span, dst: Span) -> Result<bool> {
        let m = &self.device["ssm_out.weight"];
        if !matches!(m.blocks, Some(BlockKernel::Quant)) || m.enc != Q8_0 {
            return Ok(false);
        }
        let q = g.quant.context("missing Q8_1 workspace")?;
        let n = y.size() / (4096 * 4);
        ensure!(m.cols == 4096 && (1..=8).contains(&n) && q.size() >= n * 128 * 36);
        g.grid(
            c"decode_gate_pack",
            "decode_gate_pack",
            [32, n],
            128,
            &mut [
                y.into(),
                z.into(),
                self.get("ssm_norm.weight").into(),
                q.into(),
            ],
        )?;
        m.packed_mv(g, q, dst, n)?;
        Ok(true)
    }

    /// Leaves the read gates of `sub` in `gates` and the scales of `norm_pack`
    /// in `scales`, four for each token. Returns false, launching nothing, if
    /// the matrices have other encodings.
    pub fn decode_hc(
        &self,
        g: &Gpu,
        sub: Hc,
        (streams, inject): (Span, Option<Span>),
        scales: Span,
        code: Span,
        gates: Span,
    ) -> Result<bool> {
        let Some(q) = g.quant else { return Ok(false) };
        let write = sub != Hc::Output;
        let [gain, down, up] = sub.weights();
        let down = &self.device[down];
        let up = &self.device[up];
        if !matches!(down.blocks, Some(BlockKernel::Quant))
            || !matches!(up.blocks, Some(BlockKernel::Quant))
            || (down.enc, down.cols, down.rows) != (Q8_0, 8192, if write { 260 } else { 256 })
            || !matches!(up.enc, Q6_K | Q8_0)
            || (up.cols, up.rows) != (256, 8192)
        {
            return Ok(false);
        }
        let n = scales.size() / (4 * 4);
        ensure!(
            (1..=8).contains(&n)
                && gates.size() >= n * 8192 * 4
                && code.size() >= n * down.rows * 4
                && q.size() >= n * 256 * 36
                && (write || inject.is_none())
        );
        let inject = inject.map(|values| (code, values));
        norm_pack(g, (streams, self.get(gain), scales), inject, q, 0, n)?;
        down.packed_mv(g, q, code, n)?;
        hc_code(g, code, write, Some((q, up.enc)), n)?;
        up.packed_mv(g, q, gates, n)?;
        Ok(true)
    }
}
