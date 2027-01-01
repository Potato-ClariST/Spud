//! Single-stream NextN wiring follows MIT llama.cpp #35028, nemochonk.cpp
//! build_mtp and build_trunk, and the Mistral Nano params.json MTP section.
use super::*;

impl Runtime {
    pub(super) fn draft_norm(&self, name: &str, x: Span, out: Span, rows: usize) -> Result<()> {
        let w = &self.layers[self.trunk()];
        norm::Norm {
            eps: self.spec.nemochonk_rules.as_ref().unwrap().rms_norm_eps,
            offset: 0.,
            layer: false,
        }
        .apply(
            &self.gpu,
            self.spec.hidden_size,
            rows,
            x,
            Some(w[name].data),
            None,
            out,
        )
    }
    fn draft_linear(&self, name: &str, x: Span, out: Span, rows: usize) -> Result<()> {
        let m = self.layers[self.trunk()][name];
        let input = linear::pack(&self.gpu, m, x, self.work.pack_work, rows)?;
        linear::project(&self.gpu, m, input, out, rows)
    }
    fn combine(&self, tokens: &[u32], previous: Span) -> Result<()> {
        let a = &self.work;
        let rows = tokens.len();
        a.ids.upload(tokens)?;
        let embedding = if self
            .spec
            .nemochonk_rules
            .as_ref()
            .unwrap()
            .separate_mtp_vocab
        {
            self.layers[self.trunk()]["nextn.token_embd"]
        } else {
            self.globals["token_embd"]
        };
        embed::lookup(&self.gpu, embedding, a.ids, a.cur, rows)?;
        self.draft_norm("nextn.enorm", a.cur, a.norm, rows)?;
        self.draft_norm("nextn.hnorm", previous, a.shortcut, rows)?;
        let h = self.spec.hidden_size;
        hc::pairs(&self.gpu, (a.norm, h), a.shortcut, a.k_conv, h, 1, rows)?;
        self.draft_linear("nextn.eh_proj", a.k_conv, a.streams, rows)
    }
    // Teacher forcing needs only the new attention keys, values and index.
    // No unverified draft state may be carried over into the next round.
    pub(super) fn teacher(&self, ids: &[u32]) -> Result<()> {
        let a = &self.work;
        let rows = ids.len();
        let h = self.spec.hidden_size;
        let prev = a.hidden.context("no companion")?;
        self.combine(ids, prev)?;
        self.draft_norm("attn_norm", a.streams, a.cur, rows)?;
        self.draft_linear("attn_k", a.cur, a.k, rows)?;
        self.draft_linear("attn_v", a.cur, a.v, rows)?;
        self.kv_caches
            .last()
            .unwrap()
            .stage(&self.gpu, a.k, a.v, rows)?;
        self.draft_linear("indexer.attn_k", a.cur, a.idx_k, rows)?;
        let w = &self.layers[self.trunk()];
        let r = self.spec.nemochonk_rules.as_ref().unwrap();
        norm::Norm {
            eps: r.layer_norm_eps,
            offset: 0.,
            layer: true,
        }
        .apply_bias(
            &self.gpu,
            r.indexer_dim,
            rows,
            a.idx_k,
            Some(w["indexer.k_norm"].data),
            Some(w["indexer.k_norm.bias"].data),
            a.idx_k,
        )?;
        self.idx_caches
            .last()
            .unwrap()
            .stage(&self.gpu, a.idx_k, rows)?;
        prev.floats(0, h).copy_from(prev.floats(rows * h, h))
    }
    #[cfg(test)]
    pub fn draft(&mut self, token: u32, offset: usize) -> Result<()> {
        self.proposal(token, offset, false).map(drop)
    }
    pub fn proposal(&mut self, token: u32, offset: usize, greedy: bool) -> Result<Option<u32>> {
        ensure!(
            offset < 4
                && self.position + offset < self.ctx
                && (token as usize) < self.spec.vocab_size
        );
        let h = self.spec.hidden_size;
        let states = self.work.hidden.context("no companion")?;
        let recurrent = states.floats((self.tile + 1) * h, h);
        self.combine(&[token], if offset == 0 { states } else { recurrent })?;
        self.work.topk_err.part(0, 4).clear()?;
        self.run_layer(self.trunk(), 1, false, offset)?;
        self.draft_norm("nextn.shared_head_norm", self.work.streams, recurrent, 1)?;
        if self
            .spec
            .nemochonk_rules
            .as_ref()
            .unwrap()
            .separate_mtp_vocab
        {
            self.draft_linear("nextn.output", recurrent, self.work.logits, 1)?;
        } else {
            self.head(recurrent, 1)?;
        }
        if greedy {
            sample::queue(
                &self.gpu,
                self.work.logits.floats(0, self.spec.vocab_size),
                self.work.attn_partial,
                self.work.topk_err.floats(1, 1),
                sample::GREEDY,
            )?;
        }
        self.finish_routes(1, false, true)?;
        ensure!(
            !greedy || (self.record[1] as usize) < self.spec.vocab_size,
            "invalid draft logits"
        );
        let pos = self.position + offset;
        let kv = self.kv_caches.last().unwrap();
        let idx = self.idx_caches.last().unwrap();
        kv.live
            .part(pos * kv.bytes, kv.bytes)
            .copy_from(kv.pending.part(0, kv.bytes))?;
        idx.live
            .part(pos * 256, 256)
            .copy_from(idx.pending.part(0, 256))?;
        Ok(greedy.then_some(self.record[1]))
    }
    /// The recursive chain sees a temporary suffix. Save and restore those
    /// exact bytes even when sampling, cancellation or a projection fails.
    pub fn with_draft<T>(&mut self, n: usize, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        ensure!((1..=4).contains(&n) && self.position + n <= self.ctx);

        let h = self.spec.hidden_size;
        let backup = self
            .work
            .hidden
            .context("no companion")?
            .floats((self.tile + 2) * h, h);
        let kv = self.kv_caches.last().unwrap();
        let idx = self.idx_caches.last().unwrap();
        let v = kv.live.part(self.position * kv.bytes, n * kv.bytes);
        let k = idx.live.part(self.position * 256, n * 256);
        let bv = backup.part(0, v.size());
        let bk = backup.part(v.size(), k.size());
        bv.copy_from(v)?;
        bk.copy_from(k)?;
        let result = f(self);
        v.copy_from(bv)?;
        k.copy_from(bk)?;
        result
    }
}
