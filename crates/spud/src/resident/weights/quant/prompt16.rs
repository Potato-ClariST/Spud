//! Long prompt tiles with FP16 operands, see prompt16.hip.
use super::*;

/// The product of `n` rows packed by `pack16` with any whole matrix of `k`
/// columns and `r` rows.
pub fn whole16(
    g: &Gpu,
    label: &str,
    (enc, data): (Encoding, Span),
    [k, r]: [usize; 2],
    q: Span,
    y: Span,
    n: usize,
) -> Result<()> {
    let [kernel, tail] = half_kernels(enc).whole;
    ensure!(
        k.is_multiple_of(256)
            && enc.bytes(&[k as u64, r as u64])? <= data.size() as u64
            && q.size() >= bytes16(n, k)
            && y.size() >= n * r * 4
    );
    // A remainder of up to 16 rows gets its own small group.
    let whole = if r % 64 > 0 && r % 64 <= 16 {
        r / 64
    } else {
        r.div_ceil(64)
    };
    // Four waves lose less to a short last group.
    let half = enc == Q8_0 && n % 512 > 0 && n % 512 <= 256;
    let launch = |kernel: &'static CStr, dims: [usize; 2], threads, first: usize| {
        g.grid(
            kernel,
            label,
            dims,
            threads,
            &mut [
                data.into(),
                q.into(),
                y.into(),
                u32::try_from(r)?.into(),
                u32::try_from(k)?.into(),
                u32::try_from(n)?.into(),
                u32::try_from(first)?.into(),
            ],
        )
    };
    #[cfg(feature = "matrix-trial")]
    if g.window.is_none()
        && !g.capturing()
        && let Some(panel) = g.policy.matrix.prompt(enc, [k, r], n)
    {
        if panel.groups > 0 {
            launch(panel.bulk, [whole, panel.groups], 256, 0)?;
        }
        if let Some((name, threads)) = panel.tail {
            launch(name, [whole, 1], threads, panel.groups * 512)?;
        }
        return Ok(());
    }
    #[cfg(feature = "matrix-trial")]
    if g.policy.decode.stream
        && (128..=8192).contains(&n)
        && k >= 1024
        && r >= 64
        && r.is_multiple_of(64)
        && matches!(enc, IQ3_XXS | IQ3_S)
    {
        let name = if enc == IQ3_XXS {
            c"iqd_stream_10"
        } else {
            c"iqd_stream_12"
        };
        return launch(name, [whole, n.div_ceil(512)], 256, 0);
    }
    #[cfg(feature = "wmma-trial")]
    if g.policy.short_iq3
        && enc == IQ3_XXS
        && n >= ROWS
        && (1..=256).contains(&(n % 512))
        && r > 0
        && r.is_multiple_of(64)
        && k >= 1024
    {
        // Use the ordinary kernel for the complete panels. The short kernel
        // takes a token offset instead of the row offset used by the row tail.
        if n >= 512 {
            launch(kernel, [whole, n / 512], 256, 0)?;
        }
        return launch(c"p16_any_10_short", [whole, 1], 256, n / 512 * 512);
    }
    if whole > 0 {
        if half {
            launch(c"p16_q8_4", [whole, n.div_ceil(256)], 128, 0)?;
        } else {
            // The full kernels omit lane and store masks in both dimensions.
            let kernel = match (enc, n % 512, r % 64) {
                (Q8_0, 0, 0) if k >= 1024 => c"p16_q8_full",
                (Q4_K, 0, 0) if k >= 1024 => c"p16_q4_full",
                (IQ4_XS, 0, 0) if k >= 1024 => c"p16_iq4_full",
                (Q5_K, 0, 0) if k >= 1024 => c"p16_q5_full",
                (Q6_K, 0, 0) if k >= 1024 => c"p16_q6_full",
                _ => kernel,
            };
            launch(kernel, [whole, n.div_ceil(512)], 256, 0)?;
        }
    }
    if whole * 64 < r {
        launch(tail, [1, n.div_ceil(128)], 64, whole * 64)?;
    }
    Ok(())
}

/// Whether `pack_tokens` stored FP16 rows for a prompt tile of `tokens`.
pub fn half_tokens(packed: Option<Span>, tokens: usize) -> bool {
    packed.is_some_and(|p| p.size() == bytes16(tokens, 2048))
}

/// Gate and up of routed pairs, left in `dst` as the down projection's operand.
pub(super) fn gate_up16(
    g: &Gpu,
    enc: Encoding,
    [gate, up]: [Span; 2],
    x: Span,
    dst: Span,
    (n, tokens): (usize, usize),
    (tiles, pairs): (Span, Span),
) -> Result<()> {
    let [_, _, kernel] = half_kernels(enc).expert;
    ensure!(x.size() >= bytes16(tokens, 2048) && dst.size() >= bytes16(n, 512));
    g.grid(
        kernel,
        kernel.to_str().unwrap(),
        [8, tiles.size() / 12],
        128,
        &mut [
            gate.into(),
            up.into(),
            x.into(),
            dst.into(),
            2048u32.into(),
            512u32.into(),
            u32::try_from(n)?.into(),
            u32::try_from(tokens)?.into(),
            tiles.into(),
            pairs.into(),
        ],
    )
}

/// Shorter tiles keep the Q8_1 kernels that decode also uses.
pub const ROWS: usize = crate::plan::tile::HALF_ROWS;

/// The experimental split and indexed tiles are schedules of the Q8_1 kernels.
pub(super) fn experts16(g: &Gpu, tokens: usize) -> bool {
    g.policy.prompt16 && !g.policy.split_mmq && !g.policy.indexed_mmq && tokens >= ROWS
}

/// Bytes of `n` rows of `cols` columns, half of their FP32 size.
pub fn bytes16(n: usize, cols: usize) -> usize {
    n * cols * 2
}

/// Stores rows as 16 x 16 tiles in `dst`.
pub fn pack16(g: &Gpu, x: Span, pitch: usize, cols: usize, n: usize, dst: Span) -> Result<Span> {
    pack_tiles(g, c"p16_pack", x, pitch, cols, n, dst)
}

/// The operand of `expert16`.
pub(super) fn pack_pairs16(
    g: &Gpu,
    x: Span,
    pitch: usize,
    cols: usize,
    n: usize,
    dst: Span,
) -> Result<Span> {
    pack_tiles(g, c"p16_pack_pairs", x, pitch, cols, n, dst)
}

/// SwiGLU rows of 512 as the operand of the routed down projection.
pub(super) fn swiglu16(g: &Gpu, gate: Span, up: Span, n: usize, dst: Span) -> Result<Span> {
    ensure!(gate.size() >= n * 2048 && up.size() >= n * 2048 && dst.size() >= bytes16(n, 512));
    ensure!(u64::from(gate).is_multiple_of(16) && u64::from(up).is_multiple_of(16));
    g.grid(
        c"p16_swiglu",
        "p16_swiglu",
        [(n * 2).div_ceil(8), 1],
        256,
        &mut [
            gate.into(),
            up.into(),
            dst.into(),
            512u32.into(),
            u32::try_from(n)?.into(),
        ],
    )?;
    Ok(dst)
}

fn pack_tiles(
    g: &Gpu,
    kernel: &'static CStr,
    x: Span,
    pitch: usize,
    cols: usize,
    n: usize,
    dst: Span,
) -> Result<Span> {
    ensure!(cols.is_multiple_of(256) && pitch.is_multiple_of(4) && u64::from(x).is_multiple_of(16));
    ensure!(dst.size() >= bytes16(n, cols) && x.size() >= ((n - 1) * pitch + cols) * 4);
    g.grid(
        kernel,
        kernel.to_str().unwrap(),
        [(n * cols / 256).div_ceil(8), 1],
        256,
        &mut [
            x.into(),
            dst.into(),
            u32::try_from(pitch)?.into(),
            u32::try_from(cols)?.into(),
            u32::try_from(n)?.into(),
        ],
    )?;
    Ok(dst)
}

/// Routed experts of one matrix. `rows` counts the
/// pairs and the rows of the operand `q`. `tiles` holds the descriptors, and
/// `pairs` the token of each pair unless the operand is already per pair.
#[allow(clippy::too_many_arguments)]
pub(super) fn expert16(
    g: &Gpu,
    enc: Encoding,
    w: Span,
    q: Span,
    y: Span,
    [k, r]: [usize; 2],
    (n, rows): (usize, usize),
    (tiles, pairs): (Span, Option<Span>),
) -> Result<()> {
    let [full, half, _] = half_kernels(enc).expert;
    // An output of half the size takes FP16 rows.
    let narrow = y.size() == bytes16(n, r);
    ensure!(q.size() >= bytes16(rows, k) && (narrow || y.size() >= n * r * 4));
    let kernel = if narrow { half } else { full };
    g.grid(
        kernel,
        kernel.to_str().unwrap(),
        [r / 128, tiles.size() / 12],
        128,
        &mut [
            w.into(),
            q.into(),
            y.into(),
            u32::try_from(k)?.into(),
            u32::try_from(r)?.into(),
            u32::try_from(rows)?.into(),
            tiles.into(),
            crate::resident::gpu::Argument::Buffer(pairs.map_or(0, u64::from)),
        ],
    )
}

impl Layer {
    /// Router scores and shared-expert rows that read one FP16 operand. False
    /// without launching anything when a matrix has another kernel.
    pub(in crate::resident) fn moe_inputs16(
        &self,
        g: &Gpu,
        x: Span,
        scores: Span,
        n: usize,
    ) -> Result<bool> {
        let router = &self.device["ffn_gate_inp.weight"];
        let shared = ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"].map(|k| &self.device[k]);
        if !matches!(router.blocks, Some(BlockKernel::Halves))
            || !shared
                .iter()
                .all(|m| m.wide16(g, n) && (m.cols, m.rows) == (2048, 512))
        {
            return Ok(false);
        }
        let q = g.quant.context("missing activation workspace")?;
        pack16(g, x, 2048, 2048, n, q)?;
        ensure!(scores.size() >= n * router.rows * 4 && router.cols == 2048);
        g.grid(
            c"p16_router",
            &router.label,
            [router.rows / 64, n.div_ceil(512)],
            256,
            &mut [
                router.data.into(),
                q.into(),
                scores.into(),
                u32::try_from(router.rows)?.into(),
                2048u32.into(),
                u32::try_from(n)?.into(),
                0u32.into(),
            ],
        )?;
        Ok(true)
    }

    /// Gate and up of the shared expert from the operand of `moe_inputs16`.
    pub(in crate::resident) fn shared_inputs16(
        &self,
        g: &Gpu,
        [gate, up]: [Span; 2],
        n: usize,
    ) -> Result<()> {
        let q = g.quant.context("missing activation workspace")?;
        self.device["ffn_gate_shexp.weight"].product16(g, q, gate, n)?;
        self.device["ffn_up_shexp.weight"].product16(g, q, up, n)
    }
}

impl Matrix {
    /// Whether a prompt tile of `n` rows multiplies FP16 operands. Eight times
    /// as many columns as the usual projections cost more operand traffic than
    /// the few rows of a hyper-connection return.
    pub(in crate::resident::weights) fn wide16(&self, g: &Gpu, n: usize) -> bool {
        g.policy.prompt16
            && n >= ROWS
            && g.window.is_none()
            // Planes have their own prompt kernels, see weights/units.rs.
            && !matches!(self.enc, F32 | F16 | BF16)
            && match self.blocks {
                Some(BlockKernel::Quant | BlockKernel::DraftRows | BlockKernel::Dense(_)) => true,
                None => self.kind != 0,
                _ => false,
            }
            && self.cols.is_multiple_of(256)
            && (self.cols <= 4096 || self.enc != Q8_0)
            && (self.rows >= 512 || self.enc != Q8_0)
            && (self.cols > 256 || self.enc != Q8_0)
            && g.quant.is_some_and(|q| q.size() >= bytes16(n, self.cols))
    }
    /// The product of `n` rows packed by `pack16`.
    pub(in crate::resident) fn product16(&self, g: &Gpu, q: Span, y: Span, n: usize) -> Result<()> {
        let shape = [self.cols, self.rows];
        whole16(g, &self.label, (self.enc, self.data), shape, q, y, n)
    }

    /// Packs `x` into the operand workspace and multiplies.
    pub(super) fn prompt16(&self, g: &Gpu, x: Span, y: Span, n: usize, pitch: usize) -> Result<()> {
        let q = g.quant.context("missing activation workspace")?;
        pack16(g, x, pitch, self.cols, n, q)?;
        self.product16(g, q, y, n)
    }
}

#[test]
fn prompt16_matrix_symbols() -> Result<()> {
    use spud_format::capabilities::MATRIX_ENCODINGS;
    for (id, enc) in MATRIX_ENCODINGS.into_iter().enumerate() {
        let HalfKernels { whole, expert } = half_kernels(enc);
        let tuned = match enc {
            Q4_K => Some("q4"),
            Q5_K => Some("q5"),
            Q6_K => Some("q6"),
            _ => None,
        };
        let generic = format!("any_{id}");
        let dense = if enc == Q8_0 {
            "q8"
        } else {
            tuned.unwrap_or(&generic)
        };
        let routed = if enc == IQ4_XS {
            "iq4"
        } else {
            tuned.unwrap_or(&generic)
        };
        assert_eq!(whole[0].to_str()?, format!("p16_{dense}"));
        assert_eq!(whole[1].to_str()?, format!("p16_{dense}_tail"));
        for (name, part) in expert.into_iter().zip(["expert", "down", "gate_up"]) {
            assert_eq!(name.to_str()?, format!("p16_{part}_{routed}"));
        }
    }
    Ok(())
}
