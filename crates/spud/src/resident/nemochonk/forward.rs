use super::*;

/// The mailbox stores layer-major routes at the original verification width.
/// The native companion admits at most one replacement per layer per round.
/// Plain decode and direct verification age the cache once per committed row.
pub(super) fn promotion_batches(
    record: &[u32],
    layers: usize,
    top: usize,
    rows: usize,
    keep: usize,
    companion: bool,
) -> Result<impl Iterator<Item = std::slice::ChunksExact<'_, u32>>> {
    ensure!(keep > 0 && keep <= rows && top > 0 && record.first() == Some(&0));
    let width = rows.checked_mul(top).context("invalid route width")?;
    let len = layers.checked_mul(width).context("invalid route count")?;
    let routes = record
        .get(1..)
        .and_then(|rest| rest.get(rows..))
        .and_then(|rest| rest.get(..len))
        .context("incomplete target routes")?;
    let used = keep * top;
    let pitch = if companion { used } else { top };
    Ok(routes
        .chunks_exact(width)
        .map(move |layer| layer[..used].chunks_exact(pitch)))
}

impl Runtime {
    pub fn forward(
        &mut self,
        ids: &[u32],
        logits: bool,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<()> {
        self.target(ids, usize::from(logits), false, &mut cancel)?;
        self.commit_prefix(ids, ids.len())
    }

    /// Combine the greedy result, routing telemetry and validation into one ordered read.
    pub fn greedy_step(&mut self, id: u32, cancel: impl FnMut() -> bool) -> Result<u32> {
        self.evaluate(&[id], 1, false, &[sample::GREEDY], cancel)?;
        self.commit_prefix(&[id], 1)?;
        Ok(self.record[1])
    }
    pub fn verify(
        &mut self,
        ids: &[u32],
        draws: &[sample::Draw],
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Vec<u32>> {
        ensure!(self.work.hidden.is_none() && (2..=3).contains(&ids.len()));
        self.evaluate(ids, ids.len(), true, draws, &mut cancel)?;
        let n = super::super::verified_prefix(ids, &self.record[1..=ids.len()]);
        let predictions = self.record[1..=n].to_vec();
        self.commit_prefix(ids, n)?;
        Ok(predictions)
    }
    pub fn target(
        &mut self,
        ids: &[u32],
        outputs: usize,
        verify: bool,
        cancel: impl FnMut() -> bool,
    ) -> Result<()> {
        self.evaluate(ids, outputs, verify, &[], cancel)
    }

    pub fn greedy_window(
        &mut self,
        inputs: &[u32],
        cancel: impl FnMut() -> bool,
    ) -> Result<Vec<u32>> {
        ensure!(self.work.hidden.is_some());
        ensure!(inputs.len() <= 5);
        self.evaluate(
            inputs,
            inputs.len(),
            true,
            &[sample::GREEDY; 5][..inputs.len()],
            cancel,
        )?;
        Ok(self.record[1..=inputs.len()].to_vec())
    }
    fn evaluate(
        &mut self,
        ids: &[u32],
        outputs: usize,
        verify: bool,
        draws: &[sample::Draw],
        mut cancel: impl FnMut() -> bool,
    ) -> Result<()> {
        let rows = ids.len();
        if rows > 5
            || rows > 1 && !verify
            || self
                .loan_end
                .is_some_and(|end| self.position.saturating_add(rows) > end)
        {
            self.recall()?;
        }
        ensure!(outputs <= rows && (!verify || rows <= self.versions));
        let h = self.spec.hidden_size;
        ensure!(
            crate::plan::KvRows::fits(self.position, rows, self.ctx, self.tile)
                && ids.iter().all(|&id| (id as usize) < self.spec.vocab_size),
            "invalid nemochonk tile"
        );
        self.work.topk_err.part(0, 4).clear()?;
        self.work.ids.upload(ids)?;
        embed::lookup(
            &self.gpu,
            self.globals["token_embd"],
            self.work.ids,
            self.work.cur,
            rows,
        )?;
        self.gpu
            .inject_projected(self.position, rows, h, self.work.cur)?;
        hc::broadcast(&self.gpu, self.work.cur, self.work.streams, h, rows)?;
        for i in 0..self.trunk() {
            if i % 8 == 0 {
                ensure!(!cancel(), "cancelled before commit");
                if self.checks.due(i, rows, verify) {
                    self.peaks.update(&guard(self.headroom)?);
                }
            }
            self.run_layer(i, rows, verify, 0)?;
        }
        let t_head = self.breakdown.enabled.then(Instant::now);
        let eps = self.spec.nemochonk_rules.as_ref().unwrap().rms_norm_eps;
        let a = &self.work;
        // The final readout is identical for the draft and the target head.
        // A companion keeps all teacher states. The sliding window only
        // needs the suffix that can still be attended by the next proposal.
        #[cfg(feature = "dflash-eval")]
        let captured = self.flash.as_ref().map_or(0, |f| f.capture_rows(rows));
        #[cfg(not(feature = "dflash-eval"))]
        let captured = 0;
        let count = if a.hidden.is_some() {
            rows
        } else {
            outputs.max(captured)
        };
        if count > 0 {
            let readout = a.hidden.map_or(a.norm, |states| states.floats(h, rows * h));
            hc::read_norm(
                &self.gpu,
                a.streams.floats((rows - count) * 3 * h, count * 3 * h),
                self.globals["hc_head_read"].data,
                Some(self.globals["output_norm"].data),
                readout,
                h,
                count,
                eps,
            )?;
            #[cfg(feature = "dflash-eval")]
            if let Some(f) = &self.flash {
                f.capture(&self.gpu, readout, self.trunk(), count)?;
            }
            if outputs > 0 {
                ensure!(outputs == 1 || verify || a.hidden.is_some());
                self.head(readout.floats((count - outputs) * h, outputs * h), outputs)?;
                if let Some(t) = t_head {
                    self.gpu.sync_compute()?;
                    self.breakdown.hc_embed_head_s += t.elapsed().as_secs_f64();
                }
            }
        }
        if !draws.is_empty() {
            ensure!(outputs == rows && draws.len() == rows);
            for (row, &draw) in draws.iter().enumerate() {
                sample::queue(
                    &self.gpu,
                    a.logits
                        .floats(row * self.spec.vocab_size, self.spec.vocab_size),
                    a.attn_partial,
                    a.topk_err.floats(1 + row, 1),
                    draw,
                )?;
            }
        }
        self.finish_routes(rows, verify, false)?;
        ensure!(
            draws.is_empty()
                || self.record[1..=rows]
                    .iter()
                    .all(|&id| (id as usize) < self.spec.vocab_size),
            "invalid or fully masked logits"
        );
        ensure!(!cancel(), "cancelled before commit");
        if rows > 1 && !verify {
            self.peaks.update(&guard(self.headroom)?);
        }
        Ok(())
    }

    pub(super) fn finish_routes(&mut self, rows: usize, verify: bool, draft: bool) -> Result<()> {
        let width = rows * self.spec.top_k();
        let end = if draft {
            self.layers.len()
        } else {
            self.trunk()
        };
        let n = if rows == 1 || verify {
            1 + rows + end * width
        } else {
            1
        };
        self.work.topk_err.read(&mut self.record[..n])?;
        ensure!(self.record[0] == 0, "non-finite score in DSA indexer");
        if n > 1 {
            for i in (if draft { end - 1 } else { 0 })..end {
                if let Some(t) = &self.layers[i].expert_table
                    && t.direct()
                {
                    let first = 1 + rows + i * width;
                    #[cfg(feature = "matrix-trial")]
                    if t.pairs().is_some() {
                        t.account_pairs(&mut self.record[first..first + width], &mut self.traffic)?;
                        continue;
                    }
                    let ids = &self.record[first..first + width];
                    // Charge every actual read, even for rejected rows and draft passes.
                    t.account(ids, &mut self.traffic)?;
                }
            }
        }
        Ok(())
    }

    fn promote_prefix(&mut self, rows: usize, keep: usize) -> Result<()> {
        // A multi-row prefill recalls the loan before evaluation. Only a
        // single token or a recorded target window can still have one here.
        if self.full.is_none() {
            return Ok(());
        }
        ensure!(rows <= self.versions);
        #[cfg(feature = "dflash-eval")]
        let frequent = self.flash.as_ref().is_some_and(|f| f.adaptive);
        #[cfg(not(feature = "dflash-eval"))]
        let frequent = false;
        let batches = promotion_batches(
            &self.record,
            self.trunk(),
            self.spec.top_k(),
            rows,
            keep,
            self.work.hidden.is_some(),
        )?;
        for (i, routes) in batches.enumerate() {
            if let Some(t) = &mut self.layers[i].expert_table
                && t.direct()
            {
                let step = (self.position + i % 8 + 1) as u32;
                for (offset, route) in routes.enumerate() {
                    if t.promote(&self.gpu, route, step + offset as u32, frequent)? {
                        self.online += 1;
                        self.traffic.promotion_bytes += (t.up_bytes + t.down_bytes) as u64;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn commit_prefix(&mut self, ids: &[u32], rows: usize) -> Result<()> {
        ensure!(crate::plan::KvRows::fits(
            self.position,
            rows,
            self.ctx,
            ids.len()
        ));
        // Both greedy and sampled MTP know the accepted prefix here. Reuse
        // the validated host record before mutating teacher or KV state.
        self.promote_prefix(ids.len(), rows)?;
        if self.work.hidden.is_some() {
            self.teacher(&ids[..rows])?;
        }
        #[cfg(feature = "dflash-eval")]
        if let Some(f) = &self.flash {
            f.commit(&self.gpu, self.position, rows)?;
        }
        kv::commit(
            &self.gpu,
            self.work.kv_desc,
            &self.commits,
            self.position,
            rows,
        )?;
        let version = if ids.len() <= self.versions {
            rows - 1
        } else {
            0
        };
        gdp::commit_version(
            &self.gpu,
            self.work.gdp_desc,
            self.gdp_states.len(),
            version,
        )?;
        // The next sample, upload or checkpoint is ordered after both commits.
        #[cfg(feature = "matrix-trial")]
        if self.committed.is_some() {
            self.remember_prefix(ids.len(), rows)?;
        }
        self.position += rows;
        Ok(())
    }

    pub(super) fn head(&self, x: Span, rows: usize) -> Result<()> {
        let m = self.globals["output"];
        let input = linear::pack(&self.gpu, m, x, self.work.pack_work, rows)?;
        linear::project(&self.gpu, m, input, self.work.logits, rows)
    }
    pub(super) fn trunk(&self) -> usize {
        self.layers.len() - usize::from(self.work.hidden.is_some())
    }
    #[cfg(test)]
    pub fn sample_row(&self, row: usize) -> Result<u32> {
        let n = self.spec.vocab_size;
        sample::pick(
            &self.gpu,
            self.work.logits.floats(row * n, n),
            self.work.attn_partial,
            self.work.ids,
            sample::GREEDY,
        )
    }
    pub fn logits_row(&self, row: usize, out: &mut [f32]) -> Result<()> {
        ensure!(out.len() == self.spec.vocab_size);
        self.work
            .logits
            .floats(row * out.len(), out.len())
            .read(out)?;
        ensure!(out.iter().all(|v| v.is_finite()), "nonfinite logits");
        Ok(())
    }
    pub fn sample_greedy(&self) -> Result<u32> {
        sequence::Device::sample(self, sample::GREEDY)
    }
}

impl sequence::Device for Runtime {
    fn scores(&self) -> sequence::Scores<'_> {
        sequence::Scores {
            gpu: &self.gpu,
            row: self.work.logits.floats(0, self.spec.vocab_size),
            work: self.work.attn_partial,
            id: self.work.ids,
        }
    }
}
