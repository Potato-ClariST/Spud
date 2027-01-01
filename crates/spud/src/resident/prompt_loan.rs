//! Scoped, cold-only prompt workspace. Decode and cache retries always use
//! the original bank addresses. No new GPU allocation occurs on a request.
use super::*;
use plan::workspace::{PROMPT_BANKS, PromptLayout, prompt_layout};

pub(super) struct Saved {
    tile: usize,
    banks: [Span; PROMPT_BANKS],
    quant: Span,
}

impl Runtime {
    #[cfg(feature = "dflash-eval")]
    fn draft_can_widen(&self) -> bool {
        // Captures and commits take just the trailing HISTORY rows. The
        // draft has its own buffers, independent of the compact KV views.
        self.draft_taps
            .is_none_or(|dst| dst.size() >= dflash::HISTORY * dflash::QWEN_TAPS.width() * 4)
    }

    /// Whether any prompt can borrow. A pageable suffix leaves no pool, shared
    /// prompt tiles use the same cache space, a small DFlash tap buffer cannot hold a full history,
    /// and a small cache cannot hold the workspace of a wider tile.
    pub(super) fn lends_prompts(&mut self) -> bool {
        #[cfg(feature = "dflash-eval")]
        if !self.draft_can_widen() {
            return false;
        }
        self.gpu.policy.reuse_prefill.is_none()
            && self
                .prompt_pool
                .is_some_and(|pool| self.wider_tile(pool, self.tile + 129).is_some())
    }

    /// The widest tile that a cold prompt of `n` tokens leaves room for.
    fn wider_tile(&mut self, pool: Span, n: usize) -> Option<PromptLayout> {
        prompt_layout(
            pool.size() / PROMPT_BANKS,
            n * self.cache.values.row_bytes(),
            self.scratch.size(),
            self.tile,
            self.pinned.batch.data().len() / 2048,
        )
    }

    /// Prefer one loan for the whole prompt. When the final KV rows would
    /// overlap the workspace, borrow only for a bounded prefix.
    /// Price both phases, including the last partial tile after restoration.
    pub(super) fn prefill_loan(&mut self, n: usize) -> Result<Option<(usize, Saved)>> {
        let Some(pool) = self.prompt_pool else {
            return Ok(None);
        };
        if let Some(saved) = self.begin_prompt_loan(n)? {
            return Ok(Some((n - 1, saved)));
        }
        if n <= self.cache.ctx / 2 || n > self.cache.ctx {
            return Ok(None);
        }
        let rows = n - 1;
        let mut best = rows.div_ceil(self.tile);
        let mut prefix = 0;
        // Expansion needs two disjoint views of every compacted bank.
        let step = plan::MAX_TILE as usize;
        for blocks in (1..=self.cache.ctx / 2 / step).rev() {
            let Some(layout) = self.wider_tile(pool, blocks * step) else {
                continue;
            };
            let len = blocks * step;
            let tiles = len.div_ceil(layout.tile) + (rows - len).div_ceil(self.tile);
            if tiles < best {
                best = tiles;
                prefix = len;
            }
            if layout.tile == step {
                break;
            }
        }
        if prefix == 0 {
            return Ok(None);
        }
        Ok(self.begin_prompt_loan(prefix)?.map(|saved| (prefix, saved)))
    }

    pub(super) fn begin_prompt_loan(&mut self, n: usize) -> Result<Option<Saved>> {
        let Some(pool) = self.prompt_pool else {
            return Ok(None);
        };
        let Some(quant) = self.gpu.quant else {
            return Ok(None);
        };
        // Tails below 128 rows use the short tile arithmetic. One full tile and
        // such a tail keep their split. Longer prompts may still change theirs.
        if n <= self.tile + 128
            || n > self.cache.ctx
            || self.prompt_work.is_some()
            || self.loan.is_some()
            || self.stream.is_none()
            || self.gpu.window.is_some()
            || !self.gpu.images.is_empty()
            || !self.gpu.policy.gpu_prompt_groups
            || self.gpu.policy.reuse_prefill.is_some()
            || self.gpu.spill.is_some()
        {
            return Ok(None);
        }
        #[cfg(feature = "dflash-eval")]
        if !self.draft_can_widen() {
            return Ok(None);
        }
        let Some(layout) = self.wider_tile(pool, n) else {
            return Ok(None);
        };
        debug_assert!(self.pinned.batch.data().len() >= layout.tile * 2048);
        self.gpu.sync()?;
        let saved = Saved {
            tile: self.tile,
            banks: std::array::from_fn(|i| self.cache.kv[i]),
            quant,
        };
        self.bind_prompt(pool, layout);
        self.extend_staging(n * self.cache.values.row_bytes());
        Ok(Some(saved))
    }

    /// The remaining banks keep their addresses. Their rows past the prompt
    /// hold staged experts, enough for more than one layer, so the copies of a
    /// layer can start while the previous one still computes.
    fn extend_staging(&mut self, active: usize) {
        const LAYERS: usize = 2;
        // The occupancy report describes a ring of constant size.
        if !self.gpu.policy.prompt16
            || self.gpu.policy.host_gather
            || self.gpu.diagnostics.profile.is_some()
        {
            return;
        }
        let direct = self.weights.layers.iter().all(|l| {
            l.host
                .iter()
                .filter(|(name, _)| name.ends_with("_exps.weight"))
                .all(|(_, m)| m.overflow.is_none() && m.data.pinned())
        });
        let Some(stream) = self.stream.as_mut().filter(|_| direct) else {
            return;
        };
        let size = stream.slot_bytes();
        let batches = 256usize.div_ceil(self.gpu.policy.stage_triples);
        let tails = self.cache.kv[PROMPT_BANKS..].iter().flat_map(|bank| {
            let start = (u64::from(*bank) as usize + active).next_multiple_of(256)
                - u64::from(*bank) as usize;
            let bank = *bank;
            (start..)
                .step_by(size.next_multiple_of(256))
                .take_while(move |at| at + size <= bank.size())
                .map(move |at| bank.part(at, size))
        });
        let spans: Vec<_> = tails.take(LAYERS * batches).collect();
        // The permanent ring is enough, only slower.
        if let Err(error) = stream.extend(spans) {
            stream.shrink();
            eprintln!("Staging experts in the permanent slots only: {error:#}");
        }
    }

    fn bind_prompt(&mut self, pool: Span, layout: PromptLayout) {
        for (i, bank) in self.cache.kv.iter_mut().enumerate().take(PROMPT_BANKS) {
            *bank = pool.part(i * layout.bank_stride, layout.bank_stride);
        }
        self.prompt_work = Some(pool.part(layout.work.offset, layout.work.bytes));
        self.gpu.quant = Some(pool.part(layout.quant.offset, layout.quant.bytes));
        self.tile = layout.tile;
        eprintln!("Prompt workspace {}", serde_json::json!(layout));
    }

    pub(super) fn end_prompt_loan(&mut self, saved: Saved, consumed: Option<usize>) -> Result<()> {
        // Restore the original views on all paths, including cancellation
        // and failed fences. The outer worker drains again on recovery.
        let compact: [Span; PROMPT_BANKS] = std::array::from_fn(|i| self.cache.kv[i]);
        self.cache.kv[..PROMPT_BANKS].copy_from_slice(&saved.banks);
        self.tile = saved.tile;
        self.gpu.quant = Some(saved.quant);
        self.prompt_work = None;
        let fence = self.gpu.sync();
        // Never leave slots over cache rows, not even after a failed fence.
        if let Some(stream) = &mut self.stream {
            stream.shrink();
        }
        fence?;
        if let Some(rows) = consumed {
            let bytes = rows * self.cache.values.row_bytes();
            ensure!(bytes <= compact[0].size());
            // Bank zero is already at its final address.
            for i in (1..PROMPT_BANKS).rev() {
                saved.banks[i]
                    .part(0, bytes)
                    .copy_from(compact[i].part(0, bytes))?;
            }
            self.gpu.sync()?;
        }
        Ok(())
    }
}
