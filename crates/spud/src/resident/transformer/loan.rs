//! A cold prompt can use idle global KV rows for larger layer batches.
//! Decode, prefix hits and the checkpoint journal keep their original views.
use super::*;
use crate::resident::residency::Pool;

// Only collapse the entire cold prefix into a single batch. Splitting
// longer prompts at new boundaries changes their attention reductions.
fn prompt_width(base: usize, n: usize) -> Option<usize> {
    let rows = n.saturating_sub(1);
    (rows > base.saturating_add(128) && rows <= 2048).then(|| rows.next_multiple_of(128))
}

impl Runtime {
    fn idle_banks(&self, end: usize) -> Option<Pool> {
        let mut pool = Pool::default();
        for i in 0..self.layers.len() {
            let (bank, suffix) = self.cache.layer(i);
            if suffix.is_some() {
                return None;
            }
            pool.lend_tail(bank, end);
        }
        Some(pool)
    }

    /// Reuse the same free banks after prefill for immutable staged weights.
    /// Reserve the whole reply plus the maximum direct verification window.
    pub(in crate::resident) fn with_decode_replicas<T>(
        &mut self,
        limit: usize,
        enabled: bool,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<(T, usize)> {
        #[cfg(feature = "dflash-eval")]
        let verify = self
            .flash
            .as_ref()
            .map_or(3, |f| (f.guesses + 1).max(3).min(self.tile));
        #[cfg(not(feature = "dflash-eval"))]
        let verify = 3;
        let end = Pool::decode_start(self.position.saturating_add(1), limit, verify, self.ctx);
        let mut replicas = Vec::new();
        let mut decode_work = None;
        if enabled
            && limit >= 16
            && !self.graph_enabled
            && !self.repack
            && self.layers.iter().any(Group::staged)
            && let Some(mut pool) = end.and_then(|n| self.idle_banks(n))
        {
            self.gpu.sync_compute()?;
            // The final prompt token and verification need only the live
            // rows. Retain the KV descriptor table and compact prefill scratch.
            if let Some(rows) = self.work.rows {
                let mut sizes = crate::plan::transformer::verification_buffers(&self.spec, verify)?;
                sizes[10] *= verify;
                let mut scratch = Pool::from_spans(&[rows]);
                if let Some(spans) = scratch.layout(sizes) {
                    let mut work = Scratch::from_spans(spans);
                    work.verification_logits = Some(work.logits);
                    work.logits = work.logits.floats(0, self.spec.vocab_size);
                    work.table = self.work.table;
                    decode_work = Some(work);
                    pool.extend(scratch);
                }
            }
            #[cfg(feature = "dflash-eval")]
            if let Some(flash) = &self.flash {
                flash.lend_capture(&mut pool, verify);
            }
            let mut remaining = self
                .layers
                .iter()
                .enumerate()
                .filter(|(_, layer)| layer.staged())
                .peekable();
            while let Some((i, layer)) = remaining.next() {
                if remaining.peek().is_none() {
                    replicas.push((i, layer.keep_stage(self.uploads.as_ref())?));
                } else if let Some(copy) = layer.replica(&mut pool)? {
                    replicas.push((i, copy));
                } else {
                    break;
                }
            }
        }
        let count = replicas.len();
        if count == 0 {
            return Ok((run(self)?, 0));
        }
        for (i, copy) in &mut replicas {
            std::mem::swap(&mut self.layers[*i], copy);
        }
        let saved_tile = self.tile;
        #[cfg(feature = "dflash-eval")]
        if self.flash.is_some() {
            self.tile = saved_tile.min(verify);
        }
        if let Some(work) = &mut decode_work {
            std::mem::swap(&mut self.work, work);
        }
        let result = run(self);
        self.tile = saved_tile;
        if let Some(work) = decode_work {
            self.work = work;
        }
        for (i, original) in replicas {
            self.layers[i] = original;
        }
        self.gpu.sync_compute()?;
        Ok((result?, count))
    }

    fn prompt_space(&self, n: usize) -> Result<Option<(usize, Scratch, kv::Store)>> {
        if !self.gpu.policy.prompt16 || self.graph_enabled || self.repack || n > self.ctx {
            return Ok(None);
        }
        let Some(tile) = prompt_width(self.tile, n) else {
            return Ok(None);
        };
        let Some(mut pool) = self.idle_banks(n) else {
            return Ok(None);
        };
        let sizes = crate::plan::transformer::buffers(&self.spec, tile)?;
        let Some(spans) = pool.layout(sizes) else {
            return Ok(None);
        };
        let Some(cache) = self.cache.prompt_view(tile, |bytes| pool.take(bytes)) else {
            return Ok(None);
        };
        Ok(Some((tile, Scratch::from_spans(spans), cache)))
    }

    pub(in crate::resident) fn with_prompt_tile<T>(
        &mut self,
        n: usize,
        cold: bool,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<(T, usize)> {
        let base = self.tile;
        if cold
            && self.position == 0
            && let Some((width, work, cache)) = self.prompt_space(n)?
        {
            self.gpu.sync_compute()?;
            cache.bind(work.table)?;
            let old_work = std::mem::replace(&mut self.work, work);
            let old_cache = std::mem::replace(&mut self.cache, cache);
            self.tile = width;
            let result = run(self);
            let fence = self.gpu.sync_compute();
            self.tile = base;
            self.cache = old_cache;
            self.work = old_work;
            fence?;
            return Ok((result?, width));
        }
        Ok((run(self)?, base))
    }
}

#[test]
fn widen_only_when_a_prompt_tile_is_saved() {
    assert_eq!(prompt_width(1024, 1153), None);
    assert_eq!(prompt_width(1024, 1537), Some(1536));
    assert_eq!(prompt_width(2048, 70000), None);
    assert_eq!(prompt_width(1024, 7207), None);
    assert_eq!(prompt_width(1024, 2049), Some(2048));
    assert_eq!(prompt_width(1024, 2050), None);
}
