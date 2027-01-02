//! Modular 3-tier hybrid runtime for NemoChonk (GDP + DSA + Latent MoE).
use super::{
    Gpu, Span,
    sequence::{self, GuardClock, Peaks, guard},
};
use super::{hip, sequence::checked};
use crate::{
    ops::{Matrix, act, attn, embed, gdp, hc, kv, linear, moe_nc, norm, sample, sparse},
    plan::{
        self, Limits,
        tiers::{ModelPlan, Tile},
    },
    resident::gpu::Transfer,
};
use anyhow::{Context, Result, ensure};
use spud_format::ModelSpec;
use spud_reference::WeightSource;
use std::{collections::HashMap, time::Instant};

mod budget;
mod cli;
mod companion;
#[cfg(feature = "dflash-eval")]
pub(crate) mod flash;
mod forward;
mod layer;
mod load;
mod placement;
#[cfg(feature = "matrix-trial")]
mod startup;
#[cfg(test)]
mod tests;
pub(super) use cli::resident;
use placement::LayerWeights;

const HEADROOM: u64 = 2048 << 20;

#[derive(Clone, Copy)]
pub(super) struct Scratch {
    pub ids: Span,
    pub streams: Span,
    pub cur: Span,
    pub shortcut: Span,
    pub norm: Span,
    pub q: Span,
    pub k: Span,
    pub v: Span,
    pub gate: Span,
    pub alpha: Span,
    pub beta: Span,
    pub g: Span,
    pub q_conv: Span,
    pub k_conv: Span,
    pub v_conv: Span,
    pub gdp_out: Span,
    pub idx_q: Span,
    pub idx_k: Span,
    pub idx_w: Span,
    pub scores: Span,
    pub topk_ids: Span,
    pub topk_err: Span,
    pub attn_partial: Span,
    pub lat_in: Span,
    pub lat_out: Span,
    pub moe_logits: Span,
    pub moe_ids: Span,
    pub moe_weights: Span,
    pub moe_xq8: Span,
    pub moe_inter: Span,
    pub moe_branches: Span,
    pub moe_slots: Span,
    pub shared_up: Span,
    pub pack_work: Span,
    pub logits: Span,
    pub hidden: Option<Span>,
    pub kv_desc: Span,
    pub gdp_desc: Span,
}

impl Scratch {
    fn new(gpu: &mut Gpu, spec: &ModelSpec, ctx: usize, tile: Tile) -> Result<Self> {
        let b = plan::nemochonk::Buffers::new(spec, ctx, tile)?;
        let before = gpu.bytes;
        let s = Self {
            ids: gpu.alloc(b.ids)?,
            streams: gpu.alloc(b.streams)?,
            cur: gpu.alloc(b.cur)?,
            shortcut: gpu.alloc(b.shortcut)?,
            norm: gpu.alloc(b.norm)?,
            q: gpu.alloc(b.q)?,
            k: gpu.alloc(b.k)?,
            v: gpu.alloc(b.v)?,
            gate: gpu.alloc(b.gate)?,
            alpha: gpu.alloc(b.alpha)?,
            beta: gpu.alloc(b.beta)?,
            g: gpu.alloc(b.g)?,
            q_conv: gpu.alloc(b.q_conv)?,
            k_conv: gpu.alloc(b.k_conv)?,
            v_conv: gpu.alloc(b.v_conv)?,
            gdp_out: gpu.alloc(b.gdp_out)?,
            idx_q: gpu.alloc(b.idx_q)?,
            idx_k: gpu.alloc(b.idx_k)?,
            idx_w: gpu.alloc(b.idx_w)?,
            scores: gpu.alloc(b.scores)?,
            topk_ids: gpu.alloc(b.topk_ids)?,
            topk_err: gpu.alloc(b.topk_err)?,
            attn_partial: gpu.alloc(b.attn_partial)?,
            lat_in: gpu.alloc(b.lat_in)?,
            lat_out: gpu.alloc(b.lat_out)?,
            moe_logits: gpu.alloc(b.moe_logits)?,
            moe_ids: gpu.alloc(b.moe_ids)?,
            moe_weights: gpu.alloc(b.moe_weights)?,
            moe_xq8: gpu.alloc(b.moe_xq8)?,
            moe_inter: gpu.alloc(b.moe_inter)?,
            moe_branches: gpu.alloc(b.moe_branches)?,
            moe_slots: gpu.alloc(b.moe_slots)?,
            shared_up: gpu.alloc(b.shared_up)?,
            pack_work: gpu.alloc(b.pack_work)?,
            logits: gpu.alloc(b.logits)?,
            hidden: if b.hidden > 0 {
                Some(gpu.alloc(b.hidden)?)
            } else {
                None
            },
            kv_desc: gpu.alloc(b.kv_desc)?,
            gdp_desc: gpu.alloc(b.gdp_desc)?,
        };
        ensure!(
            (gpu.bytes - before) as u64 == b.total(),
            "nemochonk scratch mismatch"
        );
        Ok(s)
    }
}

#[derive(Default, Clone, Copy, serde::Serialize)]
pub(crate) struct Breakdown {
    pub enabled: bool,
    pub gdp_s: f64,
    pub sparse_attn_s: f64,
    pub moe_s: f64,
    pub shared_dense_s: f64,
    pub hc_embed_head_s: f64,
}

pub(crate) struct Runtime {
    // Drop staging transfers and weight owners strictly BEFORE `gpu` (spud_close).
    mailbox: std::cell::RefCell<super::gpu::RouteMailbox>,
    stage: Option<[Transfer; 2]>,
    _embeddings: Vec<super::gpu::HostWeights>,
    globals: HashMap<String, Matrix>,
    layers: Vec<LayerWeights>,
    #[cfg(feature = "matrix-trial")]
    pub(super) committed: Option<Vec<Vec<u32>>>,
    kv_caches: Vec<kv::Cache>,
    idx_caches: Vec<sparse::IdxCache>,
    /// Both kinds of caches, in the order of their descriptors.
    commits: Vec<kv::Cache>,
    gdp_states: Vec<gdp::State>,
    attn_map: Vec<usize>,
    gdp_map: Vec<usize>,
    full: Option<Scratch>,
    #[cfg(feature = "dflash-eval")]
    pub(in crate::resident) flash: Option<super::dflash::direct::Flash>,
    versions: usize,
    pub borrowed: usize,
    /// First KV row that may be reused for expert replicas this turn.
    pub(super) loan_end: Option<usize>,
    pub online: usize,
    record: Vec<u32>,
    work: Scratch,
    spec: ModelSpec,
    pub position: usize,
    pub ctx: usize,
    pub tile: usize,
    checks: GuardClock,
    headroom: u64,
    journal: Vec<u8>,
    pub peaks: Peaks,
    pub traffic: moe_nc::TrafficStats,
    pub breakdown: Breakdown,
    pub weights_summary: plan::tiers::Bytes,
    gpu: Gpu,
}

impl Runtime {
    pub(super) fn take_images(&mut self) -> Vec<super::vision::Image> {
        std::mem::take(&mut self.gpu.images)
    }
    pub(super) fn images(
        &mut self,
        projector: Option<&super::vision::Projector>,
        images: Vec<super::vision::Image>,
        cancel: impl FnMut() -> bool,
    ) -> Result<()> {
        self.checks = GuardClock::default();
        self.recall()?;
        let a = &self.work;
        let space = [
            a.moe_inter,
            a.moe_branches,
            a.shared_up,
            a.pack_work,
            a.streams,
            a.cur,
            a.q,
            a.k,
            a.v,
            a.attn_partial,
        ];
        sequence::prepare_images(
            &mut self.gpu,
            self.headroom,
            projector,
            images,
            &space,
            cancel,
        )
    }
    pub(crate) fn configured(
        source: &dyn WeightSource,
        ctx: usize,
        limits: Option<&Limits>,
    ) -> Result<Self> {
        let (rt, _) = budget::plan_and_allocate(
            source,
            ctx,
            limits,
            Instant::now(),
            #[cfg(feature = "matrix-trial")]
            None,
        )?;
        Ok(rt)
    }

    pub(crate) fn drain(&mut self) -> Result<()> {
        self.gpu.sync()
    }
    pub(in crate::resident) fn tune_scan(
        &mut self,
        reference: f64,
    ) -> Result<super::bandwidth::scan::Scan> {
        // The warm-up may have lent all but five rows to the decode cache.
        self.recall()?;
        super::bandwidth::scan::device(&self.gpu, self.work.streams, reference)
    }

    pub fn allocated(&self) -> usize {
        self.gpu.bytes
    }

    fn recall(&mut self) -> Result<()> {
        let Some(full) = self.full else { return Ok(()) };
        self.gpu.sync()?;
        for w in &mut self.layers {
            if let Some(t) = &mut w.expert_table {
                t.recall()?;
            }
        }
        self.work = full;
        self.full = None;
        self.borrowed = 0;
        Ok(())
    }
    fn lend(&mut self) -> Result<()> {
        if self.tile <= 5 || self.full.is_some() {
            return Ok(());
        }
        let keep = plan::nemochonk::Buffers::new(
            &self.spec,
            self.ctx,
            Tile {
                rows: 5,
                half: false,
                verify: self.versions > 1,
            },
        )?;
        self.full = Some(self.work);
        let mut pool = super::residency::Pool::default();
        // Keep all persistent descriptors, MTP carry and rollback rows intact.
        macro_rules! protect {($($name:ident),*)=>{$(pool.protect(&mut self.work.$name,keep.$name);)*}}
        protect!(
            streams,
            cur,
            shortcut,
            norm,
            q,
            k,
            v,
            gate,
            alpha,
            beta,
            g,
            q_conv,
            k_conv,
            v_conv,
            gdp_out,
            idx_q,
            idx_k,
            idx_w,
            scores,
            topk_ids,
            attn_partial,
            lat_in,
            lat_out,
            moe_logits,
            moe_ids,
            moe_weights,
            moe_xq8,
            moe_inter,
            moe_branches,
            moe_slots,
            shared_up,
            pack_work
        );
        // The target and index banks have identical lifetimes. Neither
        // pending rows nor recurrent state are loaned. Keep the entire
        // requested reply and its speculative lookahead addressable.
        if let Some(end) = self.loan_end.filter(|&end| end >= self.position) {
            for &bank in &self.commits {
                pool.lend_tail(bank, end);
            }
        }
        let trunk = self.trunk();
        for round in 0..self.spec.num_experts() {
            let start = self.borrowed;
            for w in &mut self.layers[..trunk] {
                if let Some(t) = &mut w.expert_table
                    && t.direct()
                    && round < t.mapped
                    && let Some(pair) = pool.pair(t.up_bytes, t.down_bytes)
                {
                    // Keep a normal slot for warm-up and host fallback.
                    #[cfg(feature = "matrix-trial")]
                    if round == 1 {
                        let policy = &self.gpu.policy.matrix;
                        let ways = if policy.pair_wide {
                            64
                        } else {
                            policy.read_ways
                        };
                        t.reserve_pairs(&mut pool, ways, policy.seed_empty);
                    }
                    t.lend(pair);
                    self.borrowed += 1;
                }
            }
            if self.borrowed == start {
                break;
            }
        }
        Ok(())
    }
    pub fn warm(&mut self) -> Result<usize> {
        self.peaks.update(&guard(self.headroom)?);
        self.lend()?;
        self.online = 0;
        // A draft leaves fewer slots for prompt replicas. Seed one route
        // per layer, then promote from confirmed target rows as they arrive.
        let seed = self.spec.top_k();
        #[cfg(feature = "dflash-eval")]
        let seed = if self.flash.is_some() {
            seed.div_ceil(2)
        } else {
            seed
        };
        let mut loads = 0;
        let mut batch = super::residency::PageBatch::new(&self.gpu, self.work.moe_slots);
        for layer in &mut self.layers {
            if let Some(t) = &mut layer.expert_table
                && t.cache.is_some()
            {
                let n = t.warm(
                    self.full.is_some().then_some(seed),
                    Some(&mut batch),
                    &layer._mapped_owners,
                    &layer.pageable_up,
                    &layer.pageable_down,
                    self.stage.as_mut().context("missing staging")?,
                )?;
                self.traffic.promotion_bytes += (n * (t.up_bytes + t.down_bytes)) as u64;
                loads += n;
            }
        }
        self.peaks.update(&guard(self.headroom)?);
        Ok(loads)
    }

    pub fn reset_state(&mut self) -> Result<()> {
        self.loan_end = None;
        self.recall()?;
        for layer in &mut self.layers {
            if let Some(cache) = layer.expert_table.as_mut().and_then(|t| t.cache.as_mut()) {
                cache.clear();
            }
        }
        self.gpu.sync()?;
        for st in &self.gdp_states {
            st.live_s.clear()?;
            st.live_conv.clear()?;
        }
        if let Some(hidden) = self.work.hidden {
            hidden.floats(0, self.spec.hidden_size).clear()?;
        }
        self.position = 0;
        Ok(())
    }

    pub fn checkpoint(&mut self) -> Result<()> {
        self.gpu.sync()?;
        // Commit descriptors already list all K/V banks, then all index banks.
        let mut off = kv::visit_committed(&self.commits, self.position, |span, range| {
            span.read(&mut self.journal[range])
        })?;
        for st in &self.gdp_states {
            let (sb, cb) = st.byte_offsets();
            st.live_s.read(&mut self.journal[off..off + sb])?;
            off += sb;
            st.live_conv.read(&mut self.journal[off..off + cb])?;
            off += cb;
        }
        if let Some(hidden) = self.work.hidden {
            let carry = hidden.floats(0, self.spec.hidden_size);
            carry.read(&mut self.journal[off..])?;
            off += carry.size();
        }
        ensure!(off == self.journal.len());
        Ok(())
    }

    pub fn restore(&mut self, position: usize) -> Result<()> {
        self.loan_end = None;
        self.gpu.images.clear();
        self.recall()?;
        self.gpu.sync()?;
        ensure!(position <= self.ctx);
        if position == 0 {
            return self.reset_state();
        }
        let mut off = kv::visit_committed(&self.commits, position, |span, range| {
            span.upload(&self.journal[range])
        })?;
        for st in &self.gdp_states {
            let (sb, cb) = st.byte_offsets();
            st.live_s.upload(&self.journal[off..off + sb])?;
            off += sb;
            st.live_conv.upload(&self.journal[off..off + cb])?;
            off += cb;
        }
        if let Some(hidden) = self.work.hidden {
            let carry = hidden.floats(0, self.spec.hidden_size);
            carry.upload(&self.journal[off..])?;
            off += carry.size();
        }
        ensure!(off == self.journal.len());
        self.position = position;
        Ok(())
    }
}
