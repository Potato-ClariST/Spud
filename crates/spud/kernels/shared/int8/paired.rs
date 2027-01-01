// Included in weights::quant::shared_prompt by the isolated experiment.
// A batch has one immutable input version. No pointer survives across calls.
// The regular path and the shared path both invoke finish immediately after
// each pair. finish may consume/transform y, but must not overwrite the pack.

struct PairPlan<const L: usize> {
    weights: [[Span; 2]; L],
    cols: usize,
    rows: usize,
}

impl<const L: usize> PairPlan<L> {
    fn check(
        input: Span,
        n: usize,
        scratch: Span,
        output: [Span; 2],
        pairs: [[Option<&Matrix>; 2]; L],
        destination: Span,
        auxiliary: [Span; L],
    ) -> Option<Self> {
        let first = pairs.first()?[0]?;
        let (cols, rows) = (first.cols, first.rows);
        // These bounds describe measured Q8_0 x D4 specializations only.
        if !(9..=128).contains(&n) || (cols, rows) != (2048, 256) {
            return None;
        }
        let used = |s: Span, len| (u64::from(s), s.size(), len);
        let source = used(input, n * cols * 4);
        let packed = used(scratch, (n + 64) * (cols / 32) * 36);
        let a = used(output[0], n * rows * 4);
        let b = used(output[1], n * rows * 4);
        let dst = used(destination, destination.size());
        if !disjoint(&[source, packed, a, b, dst]) {
            return None;
        }
        let separate = |s: Span, bytes: usize| {
            bytes > 0 && disjoint(&[source, packed, a, b, dst, used(s, bytes)])
        };
        let bytes = rows * (cols / 32) * 34;
        let mut weights = [[input; 2]; L];
        for (i, pair) in pairs.into_iter().enumerate() {
            if !separate(auxiliary[i], auxiliary[i].size()) {
                return None;
            }
            for (j, matrix) in pair.into_iter().enumerate() {
                let m = matrix?;
                if !matches!(m.blocks, Some(BlockKernel::Quant))
                    || m.enc != Q8_0
                    || (m.cols, m.rows, m.stride) != (cols, rows, bytes)
                    || !separate(m.data, bytes)
                {
                    return None;
                }
                weights[i][j] = m.data;
            }
        }
        Some(Self { weights, cols, rows })
    }
}

impl Matrix {
    /// Project equal-shape pairs in order. Validate the complete list before
    /// a single pack is submitted. Errors from submitted work always propagate.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::resident) fn project_paired_rows<const L: usize>(
        g: &Gpu,
        input: Span,
        n: usize,
        scratch: Span,
        output: [Span; 2],
        pairs: [[Option<&Self>; 2]; L],
        destination: Span,
        auxiliary: [Span; L],
        mut ordinary: impl FnMut(usize) -> Result<()>,
        mut finish: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        let plan = if g.shared_pair_enabled() && g.window.is_none() && !g.capturing() {
            PairPlan::check(input, n, scratch, output, pairs, destination, auxiliary)
        } else {
            None
        };
        let Some(PairPlan { weights, cols, rows }) = plan else {
            for i in 0..L {
                ordinary(i)?;
                finish(i)?;
            }
            return Ok(());
        };
        // pack_into follows pack_rows with FP32 reciprocal and roundf. Never
        // substitute the half-scale pack_reference or the HC activation.
        let q = pack_into(g, input, (cols, cols), n, 1, None, scratch)?;
        for (i, [w0, w1]) in weights.into_iter().enumerate() {
            g.grid(
                c"si8p_short",
                "si8p_short",
                [rows.div_ceil(16), n.div_ceil(64)],
                128,
                &mut [
                    w0.into(),
                    w1.into(),
                    q.into(),
                    output[0].into(),
                    output[1].into(),
                    (cols as u32).into(),
                    (rows as u32).into(),
                    (n as u32).into(),
                    ((n + 64) as u32).into(),
                ],
            )?;
            finish(i)?;
        }
        Ok(())
    }
}
