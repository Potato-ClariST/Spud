use super::*;
pub(super) fn record_prompt(g: &Gpu, n: usize, consumers: usize, host_us: f64) {
    if let Some(p) = &g.diagnostics.profile {
        p.borrow_mut().q8_prompt(n, consumers, host_us);
    }
    if let Some(cost) = &g.diagnostics.q8_cost {
        cost.borrow_mut().record(n, consumers, host_us);
    }
}

impl Matrix {
    // Prompt projections use the CPU operand block size. The head and
    // hyper-connections must also agree across serial and window decode.
    // Other decode operators share their wave-packed input with fused paths.
    pub(super) fn dense_input(
        &self,
        g: &Gpu,
        x: Span,
        pitch: usize,
        n: usize,
        layout: u32,
    ) -> Result<Span> {
        let hc = matches!(
            (self.enc, self.cols, self.rows),
            (Q8_0, 8192, 256 | 260) | (Q6_K | Q8_0, 256, 8192)
        );
        let reference = hc || (self.rows == 248320 && self.enc == Q6_K) || layout != 0;
        if reference && layout != 3 {
            pack_reference(g, x, (pitch, self.cols), n, layout, self.enc, None)
        } else {
            pack(g, x, pitch, self.cols, n, layout, None)
        }
    }

    pub(super) fn packed_mv(&self, g: &Gpu, q: Span, y: Span, n: usize) -> Result<()> {
        ensure!(
            (1..=8).contains(&n)
                && y.size() >= n * self.rows * 4
                && q.size() >= n * self.cols / 32 * 36
        );
        // Specialize by native encoding and matrix geometry, independent
        // of the policy that produced this verification window.
        #[cfg(feature = "wmma-trial")]
        if g.window.is_some() && self.trial_window(g, q, y, n, false)? {
            return Ok(());
        }
        if (2..=crate::resident::VERIFY_TILE).contains(&n) {
            let verify = g.window.is_some() && matches!(n, 3 | 4);
            let kernel = match (self.enc, self.cols, self.rows) {
                (Q8_0, 8192, 256 | 260) => Some((c"window_q8_hc_down", 1, 32)),
                (Q8_0, 256, 8192) => Some((c"window_q8_hc_up", 1, 32)),
                (Q6_K, 256, 8192) if verify => Some((c"window_q6_hc_up", 4, 64)),
                (Q6_K, 2048, 248320) if verify => Some((c"window_q6_head", 4, 128)),
                (Q5_K, 2048, 4096 | 12288) if verify => Some((c"window_q5_attn", 4, 128)),
                _ => None,
            };
            if let Some((kernel, rows_per_group, threads)) = kernel {
                ensure!(
                    self.enc.bytes(&[self.cols as u64, self.rows as u64])?
                        <= self.data.size() as u64
                );
                return g.launch_named(
                    kernel,
                    &self.label,
                    self.rows / rows_per_group,
                    threads,
                    &mut [
                        self.data.into(),
                        q.into(),
                        y.into(),
                        u32::try_from(self.rows)?.into(),
                        u32::try_from(n)?.into(),
                    ],
                );
            }
        }
        let shape = [self.cols, self.rows];
        vectors(g, &self.label, (self.enc, self.data), shape, q, y, n)
    }

    pub(in crate::resident) fn quant_dense(
        &self,
        g: &Gpu,
        x: Span,
        y: Span,
        n: usize,
        pitch: usize,
    ) -> Result<()> {
        if self.wide16(g, n) {
            return self.prompt16(g, x, y, n, pitch);
        }
        // Only prompt catch-up can supply a full tile to the draft. Reuse
        // weights with MMQ there. Short replay and speculative commits
        // retain the serial dot order, including all verifier windows.
        let draft = matches!(self.blocks, Some(BlockKernel::DraftRows)) && n < 32;
        // Native low-bit prompt dots guard partial output rows and take
        // complete blocks of 64, 128 or 256 inputs. Keep previous schedules
        // for the other formats, including the Q8_0 tile with a row guard.
        let rows = draft
            || (!native_low_bits(self.enc)
                && (!self.cols.is_multiple_of(256)
                    || (self.enc != Q8_0 && !self.rows.is_multiple_of(64))));
        let vector = n == 1 || g.window.is_some() || rows;
        let layout = dense_layout(self.enc, vector);
        let measure = !vector
            && (g.diagnostics.q8_cost.is_some() || g.diagnostics.profile.is_some())
            && pitch == self.cols
            && shared_prompt::compatible(self.enc, self.blocks, self.cols, self.rows);
        let start = measure.then(std::time::Instant::now);
        let q = self.dense_input(g, x, pitch, n, layout)?;
        if let Some(start) = start {
            record_prompt(g, n, 1, start.elapsed().as_secs_f64() * 1e6);
        }
        let (r, k) = (self.rows, self.cols);
        if kernels::shared(g) && layout == 0 && !draft && matches!(self.enc, Q8_K | IQ1_M) {
            return vectors(g, &self.label, (self.enc, self.data), [k, r], q, y, n);
        }
        if rows && n > 1 && (draft || g.window.is_none()) {
            ensure!(n <= crate::plan::MAX_TILE as usize && y.size() >= n * r * 4);
            return g.grid(
                vector_kernel(self.enc)?,
                &self.label,
                [r.div_ceil(4), n],
                128,
                &mut [
                    self.data.into(),
                    q.into(),
                    y.into(),
                    u32::try_from(k)?.into(),
                    u32::try_from(r)?.into(),
                    crate::resident::gpu::Argument::U64(0),
                    0u32.into(),
                ],
            );
        }
        if vector {
            self.packed_mv(g, q, y, n)
        } else {
            self.mmq(g, q, y, n)
        }
    }

    pub(super) fn mmq(&self, g: &Gpu, q: Span, y: Span, n: usize) -> Result<()> {
        self.mmq_rows(g, q, y, n, self.rows)
    }

    pub(super) fn mmq_rows(&self, g: &Gpu, q: Span, y: Span, n: usize, r: usize) -> Result<()> {
        #[cfg(feature = "matrix-trial")]
        let mm = tile_kernel(self.enc, true)?;
        #[cfg(feature = "matrix-trial")]
        let k = self.cols;
        #[cfg(feature = "matrix-trial")]
        if self.enc == Q8_0
            && (k, r) == (8192, 260)
            && mm == c"mmq_q8"
            && g.prompt_kernel(mm, n, &[q]) == c"si8d_panel"
        {
            return g.grid(
                c"si8d_panel",
                &self.label,
                [r.div_ceil(32), n.div_ceil(128)],
                256,
                &mut [
                    self.data.into(),
                    q.into(),
                    y.floats(0, n * r).into(),
                    (k as u32).into(),
                    (r as u32).into(),
                    (n as u32).into(),
                    ((n + 64) as u32).into(),
                    crate::resident::gpu::Argument::Buffer(0),
                ],
            );
        }
        Product {
            matrix: crate::ops::Matrix {
                data: self.data,
                k: self.cols,
                n: r,
                enc: self.enc,
            },
            input: q,
            output: y,
            rows: n,
        }
        .launch(g, &self.label, Schedule::Split)
    }
}
