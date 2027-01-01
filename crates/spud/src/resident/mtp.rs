//! Opt-in MTP-1/2. Follow llama.cpp 65c9b158 qwen4exp graph_mtp
//! and common/speculative.cpp for the shifted residual and draft catch-up.
//! Check a three-row target window against the serial greedy decoder.
use super::*;
use crate::chat::terminal;
use std::time::Instant;
use weights::quant::Shortlist;

// Draw from target logits with the already matched proposal prefix.
type HostDraw<'a> = dyn FnMut(&mut [f32], &[u32]) -> u32 + 'a;
pub(super) enum TargetSampler<'a> {
    Host(&'a mut HostDraw<'a>),
    Device(DeviceSampler<'a>),
}

mod draft;
mod indexed;
mod repeated;
mod verify;
mod vocab;
#[cfg(test)]
use verify::verify;
pub(super) use vocab::{VocabArgs, Vocabulary};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(super) enum CopyMode {
    /// Try a committed continuation after two MTP predictions.
    History,
    /// Prefer long matches and let MTP extend confident indexed pairs.
    Adaptive,
}

#[derive(Clone, Copy)]
enum DraftOutput {
    Cache,
    CacheRows(Span),
    Proposal {
        ids: Span,
        index: usize,
        extra: Option<(usize, Span)>,
        margin: bool,
    },
    #[cfg(test)]
    Logits,
}

struct Draft {
    shared_eh: bool,
    block: Layer,
    cache: Cache,
    shortlist: Option<Shortlist>,
}

#[derive(Default, serde::Serialize)]
pub(super) struct Stats {
    pub ngram_matches: usize,
    pub ngram_proposed: usize,
    pub ngram_tested: usize,
    pub ngram_accepted: usize,
    /// Subset of copied extensions where history also supplied the pair.
    pub repeated_windows: usize,
    pub repeated_accepted: usize,
    /// Third MTP predictions, separate from copied IDs.
    pub extra_proposed: usize,
    pub extra_tested: usize,
    pub extra_accepted: usize,
    // Third prediction includes its readback. Verification times are for the
    // complete window, including rows rejected by the target.
    pub third_s: f64,
    pub third_verify_s: f64,
    pub third_mapped: usize,
    pub width_counts: [usize; 5],
    pub width_verify_s: [f64; 5],
    pub vocab_policy: Vocabulary,
    pub shortlist: Option<bool>,
    pub shortlist_steps: usize,
    /// Subset of ordinary shortlist steps including IDs from this request.
    pub indexed_steps: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub composition: Option<operators::draft_vocab::Coverage>,
    /// Rejected predictions whose actual target was absent at scoring time.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<[usize; 2]>,
    pub hk_steps: usize,
    pub hybrid_steps: usize,
    pub full_steps: usize,
    pub vocab_switches: usize,
    pub observed_tokens: usize,
    pub outside_shortlist: usize,
    pub outside_hk: usize,
    pub outside_hybrid: usize,
    #[serde(skip)]
    recent_misses: [u16; 2],
    pub proposed: usize,
    pub first_proposed: usize,
    pub second_proposed: usize,
    /// A second proposal was present and the first matched the target.
    pub second_tested: usize,
    pub draft_steps: usize,
    pub proposal_reads: usize,
    pub accepted: Vec<usize>,
    pub verified_rows: usize,
    pub prefill_s: f64,
    pub draft_s: f64,
    pub verify_s: f64,
    /// Subset of verification spent on the four-row MTP-2 copy windows.
    pub copy_verify_s: f64,
    /// Logical mapped weights, including all rejected rows in those windows.
    pub copy_mapped_bytes: usize,
    pub catchup_s: f64,
    pub refreshed: usize,
    pub refresh_s: f64,
    pub interim_rounds: usize,
}

#[derive(Clone, Copy, clap::ValueEnum, serde::Serialize, Default)]
#[serde(rename_all = "kebab-case")]
pub(super) enum RefreshMode {
    #[default]
    Sync,
    Async,
    Off,
}

pub(super) struct Mtp {
    lookup: Option<ngram::Index>,
    indexed: Option<(indexed::Index, Span)>,
    copy: Option<CopyMode>,
    refresh: RefreshMode,
    copier: Option<gpu::Refresh>,
    draft: Draft,
    depth: usize,
    versions: Vec<Span>,
    hidden: Span,
    saved_pending: Span,
    schedule: RefreshSchedule,
    pub stats: Stats,
}

#[derive(Default)]
pub(super) struct RefreshSchedule {
    window_start: usize,
    previous_misses: usize,
    previous_rows: usize,
    // Per-turn demand for temporary replicas only. Permanent placement,
    // saved prefixes and the workspace prior use committed routes in rt.heat.
    loan_heat: Option<residency::Heat>,
}

impl RefreshSchedule {
    const INTERVAL: usize = 64;

    pub(super) fn new(pos: usize) -> Self {
        Self {
            window_start: pos,
            ..Self::default()
        }
    }

    // Probe once enough accepted tokens can counter the capped prompt prior.
    // Charge bandwidth for every verified row, including rejected proposals.
    fn due(
        &mut self,
        pos: usize,
        budget: usize,
        rows: usize,
        rolling: bool,
        histogram: &[usize],
    ) -> bool {
        const MISSES_PER_ROW: usize = 20;
        let elapsed = pos.saturating_sub(self.window_start);
        let early = elapsed < Self::INTERVAL;
        if budget < Self::INTERVAL || rows <= self.previous_rows {
            return false;
        }
        if early
            && (!rolling
                || self.previous_rows != 0
                || self.window_start < residency::LONG_PROMPT
                || elapsed < residency::DECODE_PROBE)
        {
            return false;
        }
        let misses: usize = histogram.iter().enumerate().map(|(i, n)| i * n).sum();
        let threshold = MISSES_PER_ROW * (rows - self.previous_rows);
        let delta = misses.saturating_sub(self.previous_misses);
        // A premature replacement must be worth three times the usual cost.
        // A quiet probe leaves the entire first window intact for normal review.
        if early && delta < 3 * threshold {
            return false;
        }
        self.previous_misses = misses;
        self.previous_rows = rows;
        self.window_start = pos;
        delta >= threshold
    }

    // A quiet window can skip all the usual pressure probes. Renew before
    // forward has to recall the entire loan to protect the next KV writes.
    fn expires(pos: usize, budget: usize, width: usize, protected: usize, end: usize) -> bool {
        budget >= Self::INTERVAL
            && protected < end
            && pos.saturating_add(width) > protected
            && budget <= end.saturating_sub(pos)
    }

    pub(super) fn update(
        &mut self,
        rt: &mut Runtime,
        pos: usize,
        budget: usize,
        width: usize,
        rows: usize,
        copier: Option<&gpu::Refresh>,
    ) -> Result<(usize, f64)> {
        let Some(heat) = &rt.heat else {
            return Ok((0, 0.));
        };
        #[cfg(not(feature = "matrix-trial"))]
        let defer = false;
        #[cfg(feature = "matrix-trial")]
        let defer = self.previous_rows != 0
            && rt.window_cache
            && rt.rolling_experts
            && pos.saturating_sub(self.window_start) < rt.gpu.policy.matrix.verify.span;
        if defer || !self.due(pos, budget, rows, rt.rolling_experts, &rt.mapped_histogram) {
            if !rt.rolling_experts
                || !rt.loan.as_ref().is_some_and(|loan| {
                    Self::expires(pos, budget, width, loan.protected_end, loan.end)
                })
            {
                return Ok((0, 0.));
            }
            self.window_start = pos;
            self.previous_rows = rows;
            self.previous_misses = rt
                .mapped_histogram
                .iter()
                .enumerate()
                .map(|(i, n)| i * n)
                .sum();
        }
        let start = Instant::now();
        let copies = if rt.loan.is_some() {
            rt.refresh_loan(copier, budget, self.loan_heat.as_mut())?
        } else {
            rt.lend_cached(
                &heat.scores(),
                pos + budget,
                &residency::CacheSlots::new(),
                budget,
            )?
        };
        Ok((copies.uploads(), start.elapsed().as_secs_f64()))
    }
}

pub(super) fn allocate_versions(rt: &mut Runtime, p: &plan::Placement) -> Result<Vec<Span>> {
    let bytes = rt.cache.mutable().size();
    let size = p.reserve.verify_states as usize;
    ensure!(
        size == 3 * bytes || size == 6 * bytes,
        "invalid verifier reservation"
    );
    let slab = rt.gpu.alloc(size)?;
    ensure!(rt.gpu.bytes as u64 == p.gpu_required);
    Ok((0..size / bytes)
        .map(|i| slab.part(i * bytes, bytes))
        .collect())
}

const DRAFT_TILE: usize = 384;

impl Mtp {
    pub(super) fn enable_copy(&mut self, mode: CopyMode) -> Result<()> {
        ensure!(
            self.depth == 2 && self.lookup.is_none() && self.versions.len() == 3,
            "--mtp-copy needs MTP-2 without another lookup policy"
        );
        ensure!(
            mode != CopyMode::Adaptive || self.indexed.is_some(),
            "--mtp-copy=adaptive requires adaptive vocabulary with an indexed Q6_K draft head"
        );
        self.copy = Some(mode);
        self.stats.accepted.resize(4, 0);
        Ok(())
    }

    pub(super) fn expert_weights(&self) -> [Span; 3] {
        [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .map(|name| self.draft.block.get(name))
    }

    pub fn experiments(&mut self, shared_eh: bool, refresh: RefreshMode) -> Result<()> {
        ensure!(
            !shared_eh
                || self.draft.block.encoding("nextn.eh_proj.weight")
                    == spud_format::layout::Encoding::Q5_K,
            "--mtp-shared-eh requires a Q5_K draft"
        );
        self.draft.shared_eh = shared_eh;
        self.refresh = refresh;
        if matches!(refresh, RefreshMode::Async) {
            self.copier = Some(gpu::Refresh::new()?);
        }
        Ok(())
    }

    pub fn load(
        rt: &mut Runtime,
        pack: &dyn spud_reference::WeightSource,
        p: &plan::Placement,
        policy: Vocabulary,
        depth: plan::DraftDepth,
    ) -> Result<Option<Self>> {
        if !depth.enabled() {
            return Ok(None);
        }
        let slab = match rt.draft_slab.take() {
            Some(slab) => slab,
            None => rt.gpu.alloc(p.reserve.mtp_weights as usize)?,
        };
        let mut draft = Draft::load(rt, pack, slab)?;
        draft.shortlist = policy.initial();
        let versions = allocate_versions(rt, p)?;
        let mut stats = Stats::new(policy);
        stats.accepted.resize(versions.len(), 0);
        // Keep persistent draft inputs outside target scratch, verification
        // images and elastic loans. Use 33,280 bytes of the planner's slack.
        let split = rt
            .scratch
            .size()
            .checked_sub(plan::balance::DRAFT_TAIL)
            .context("MTP scratch")?;
        let hidden = rt.scratch.part(split, 8192 * 4);
        let saved_pending = rt.scratch.part(split + hidden.size(), 512);
        rt.scratch = rt.scratch.part(0, split);
        hidden.clear()?;
        Ok(Some(Self {
            lookup: p.ngram.then(ngram::Index::new),
            indexed: None,
            copy: None,
            refresh: RefreshMode::Sync,
            copier: None,
            draft,
            depth: if depth.five {
                5
            } else if depth.two {
                2
            } else {
                1
            },
            versions,
            hidden,
            saved_pending,
            schedule: RefreshSchedule::default(),
            stats,
        }))
    }

    pub(super) fn fence_refresh(&self) -> Result<()> {
        if let Some(copy) = &self.copier {
            copy.fence()?;
        }
        Ok(())
    }

    pub(super) fn cache(&self) -> &Cache {
        &self.draft.cache
    }

    // Draft KV and completed index groups are append-only just like the
    // target. A retry needs the pending key and the last target residual.
    pub(super) fn checkpoint(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; self.hidden.size() + self.draft.cache.pending.size()];
        let (hidden, pending) = bytes.split_at_mut(self.hidden.size());
        self.hidden.read(hidden)?;
        self.draft.cache.pending.read(pending)?;
        Ok(bytes)
    }

    pub(super) fn restore(&self, snapshot: Option<&[u8]>) -> Result<()> {
        if let Some(bytes) = snapshot {
            ensure!(bytes.len() == self.hidden.size() + self.draft.cache.pending.size());
            let (hidden, pending) = bytes.split_at(self.hidden.size());
            self.hidden.upload(hidden)?;
            self.draft.cache.pending.upload(pending)
        } else {
            self.hidden.clear()?;
            self.draft.cache.pending.clear()
        }
    }

    pub(super) fn begin_turn(&mut self, pos: usize) {
        self.reset_index();
        if let Some(index) = &mut self.lookup {
            index.reset();
        }
        self.schedule = RefreshSchedule::new(pos);
        let audit = self.stats.unavailable.is_some();
        self.stats = Stats::new(self.stats.vocab_policy);
        self.stats.unavailable = audit.then_some([0; 2]);
        self.stats
            .accepted
            .resize(self.versions.len() + usize::from(self.copy.is_some()), 0);
        self.draft.shortlist = self.stats.vocab_policy.initial();
    }

    fn reset_index(&mut self) {
        if let Some((index, _)) = &mut self.indexed {
            index.reset();
        }
    }

    // llm.asm 4e7de749 host_qwen4.asm passes residual buffers directly.
    // While the verifier is idle its first spare image can hold the draft
    // workspace, leaving all target streams intact across tiles.
    pub fn prefill(
        &mut self,
        rt: &mut Runtime,
        pos: usize,
        tokens: &[u32],
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let rows = rt.buffers(tokens.len())[0];
        self.prefill_rows(rt, pos, tokens, rows, &mut poll)
    }

    pub fn prefill_rows(
        &mut self,
        rt: &mut Runtime,
        pos: usize,
        tokens: &[u32],
        rows: Span,
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let start = Instant::now();
        ensure!(!tokens.is_empty() && rows.size() == tokens.len() * 8192 * 4);
        poll()?;
        // Prompt tiles use the entire first verifier image. The final
        // prompt row runs after placement and fits in decode scratch, as
        // do single-row extensions. Keep the freshly populated loan live.
        if tokens.len() > 1 && rt.draft_space.is_some() {
            rt.recall()?;
            // A prompt tile can overwrite the table in the first image.
            self.reset_index();
        }
        self.draft.run(
            rt,
            pos,
            &tokens[..1],
            self.hidden,
            self.versions[0],
            DraftOutput::Cache,
        )?;
        // Fit the paired embedding and normalized residual in the idle
        // verifier image. The quant workspace already covers 4 x 4096
        // columns per prompt row. Keep short chunks within the plan.
        let width = rt.tile.min(DRAFT_TILE);
        // The second image's factor record is idle until verification.
        // Upload the remaining IDs once instead of fencing each draft tile.
        let ids = if tokens.len() > width + 1 {
            let bytes = std::mem::size_of_val(&tokens[1..]);
            ensure!(bytes <= self.versions[1].size(), "short draft ID workspace");
            let ids = self.versions[1].part(0, bytes);
            rt.gpu.upload("draft.tokens.h2d", ids, &tokens[1..])?;
            Some(ids)
        } else {
            None
        };
        for i in (1..tokens.len()).step_by(width) {
            poll()?;
            let stop = tokens.len().min(i + width);
            self.draft.run(
                rt,
                pos + i,
                &tokens[i..stop],
                rows.floats(8192 * (i - 1), (stop - i) * 8192),
                self.versions[0],
                ids.map_or(DraftOutput::Cache, |ids| {
                    DraftOutput::CacheRows(ids.part((i - 1) * 4, (stop - i) * 4))
                }),
            )?;
        }
        self.hidden
            .copy_from(rows.floats((tokens.len() - 1) * 8192, 8192))?;
        self.schedule.window_start = pos + tokens.len();
        self.stats.prefill_s += start.elapsed().as_secs_f64();
        Ok(())
    }
}
mod round;
#[cfg(test)]
use round::chain_len;
#[cfg(test)]
mod tests;
