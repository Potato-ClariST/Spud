//! Exact three-tier capacity accounting for NemoChonk (GDP + DSA + Latent MoE).
use super::*;
use spud_format::ModelSpec;

#[cfg(feature = "matrix-trial")]
pub(crate) fn stream_space(limits: &Limits, held: u64) -> Result<(u64, u64)> {
    let (readings, _, _, free) = live()?;
    let available = limits
        .host_available(free, held)?
        .saturating_sub(spud_reference::Model::OBSERVATION_BYTES);
    let physical = shared_limit(&readings, available, None, None)?;
    let cap = limits.mapped_mib.map(mib).transpose()?.unwrap_or(u64::MAX);
    Ok((
        physical.min(cap.saturating_sub(held)),
        readings["dxgi_shared_used"].as_u64().unwrap_or_default(),
    ))
}

pub(crate) const DEFAULT_TILE: usize = 256;
pub(crate) const SCORE_BATCH: usize = 64;
/// Anchor plus two lookup/DFlash proposals or up to four companion tokens.
pub(crate) fn versions(spec: &ModelSpec, verify: bool) -> usize {
    if spec.mtp.is_some() {
        5
    } else if verify {
        3
    } else {
        1
    }
}
/// Longest tile with Q8_1 expert rows.
pub(super) const Q8_TILE: usize = 2048;
/// Hidden FP16 rows of the routed experts, see ops/moe_nc/group.rs.
pub(crate) const HIDDEN: usize = 16384;
/// Expert shapes of the matrix-unit kernels. A group keeps 64 rows of the up
/// matrix or 16 of the down matrix in shared memory.
pub(crate) fn half_experts(lat: usize, inter: usize) -> bool {
    lat.is_multiple_of(256) && lat <= 768 && inter.is_multiple_of(256) && inter <= 4096
}
pub(crate) const TRANSFER_BUF: u64 = 8 * MIB;

pub(crate) fn tile(limits: Option<&Limits>, ctx: u64) -> tiers::Tile {
    let req = limits.map_or(DEFAULT_TILE, |l| l.prefill_chunk as usize);
    let most = super::tile::max_rows(true, limits.is_some_and(|l| l.kernels.q8_prompt));
    tiers::Tile::new(req.min(ctx as usize).clamp(1, most), limits)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Buffers {
    pub ids: usize,
    pub streams: usize,
    pub cur: usize,
    pub shortcut: usize,
    pub norm: usize,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub gate: usize,
    pub alpha: usize,
    pub beta: usize,
    pub g: usize,
    pub q_conv: usize,
    pub k_conv: usize,
    pub v_conv: usize,
    pub gdp_out: usize,
    pub idx_q: usize,
    pub idx_k: usize,
    pub idx_w: usize,
    pub scores: usize,
    pub topk_ids: usize,
    pub topk_err: usize,
    pub attn_partial: usize,
    pub lat_in: usize,
    pub lat_out: usize,
    pub moe_logits: usize,
    pub moe_ids: usize,
    pub moe_weights: usize,
    pub moe_xq8: usize,
    pub moe_inter: usize,
    pub moe_branches: usize,
    pub moe_slots: usize,
    pub shared_up: usize,
    pub pack_work: usize,
    pub logits: usize,
    pub hidden: usize,
    pub kv_desc: usize,
    pub gdp_desc: usize,
}

impl Buffers {
    pub(crate) fn new(spec: &ModelSpec, ctx: usize, tile: impl Into<tiers::Tile>) -> Result<Self> {
        let tiers::Tile {
            rows: tile,
            half,
            verify,
        } = tile.into();
        let r = spec
            .nemochonk_rules
            .as_ref()
            .context("missing nemochonk rules")?;
        let h = spec.hidden_size;
        let sh = r.ssm_heads;
        let dk = sh * r.ssm_d_k;
        let dv = sh * r.ssm_d_v;
        let hh = r.ssm_householder;
        let aq = spec.attention.query_heads * spec.attention.head_dim;
        let akv = spec.attention.kv_heads * spec.attention.head_dim;
        let lat = r.moe_latent_size;
        let e = spec.num_experts();
        let top = spec.top_k();
        let mut f_max = 0usize;
        let mut f_moe = 0usize;
        for l in &r.layers {
            match l.ffn {
                spud_format::families::nemochonk::NemoChonkFfn::None => {}
                spud_format::families::nemochonk::NemoChonkFfn::Dense { intermediate } => {
                    f_max = f_max.max(intermediate);
                }
                spud_format::families::nemochonk::NemoChonkFfn::MoE { intermediate } => {
                    f_max = f_max.max(intermediate);
                    f_moe = f_moe.max(intermediate);
                }
            }
        }
        let q_max = dk.max(aq);
        let k_max = (dk * hh).max(aq);
        let v_max = (dv * hh).max(akv);
        let verify = versions(spec, verify);
        let attn_partial = tile.max(128 * verify) * spec.attention.query_heads * (256 + 2) * 4;
        ensure!(
            tile <= Q8_TILE || half && half_experts(lat, f_moe),
            "prompt tiles above {Q8_TILE} need FP16 prompts and smaller experts"
        );
        // Q8_1 rows, or FP16 rows if these are larger.
        let either = |q8: usize, fp16: usize| if half { q8.max(fp16) } else { q8 };
        let score_rows = tile.min(SCORE_BATCH);
        let pack_k = h.max(q_max).max(f_max).max(dv);
        let pack_work = either((tile + 64) * pack_k.div_ceil(32) * 36, tile * pack_k * 2);
        let topk_cap = r.indexer_top_k.min(ctx);
        Ok(Self {
            ids: tile * 4,
            streams: tile * r.hc_streams * h * 4,
            cur: tile * h * 4,
            shortcut: tile * h * 4,
            norm: tile * h * 4,
            q: tile * q_max * 4,
            k: tile * k_max * 4,
            v: tile * v_max * 4,
            gate: tile * dv * 4,
            alpha: tile * sh * 4,
            beta: tile * sh * hh * 4,
            g: tile * sh * 4,
            q_conv: tile * dk * 4,
            k_conv: tile * dk * hh * 4,
            v_conv: tile * dv * hh * 4,
            gdp_out: tile * dv * 4,
            idx_q: tile * r.indexer_heads * r.indexer_dim * 4,
            idx_k: tile * r.indexer_dim * 4,
            idx_w: tile * r.indexer_heads * 4,
            scores: score_rows * ctx * 4,
            topk_ids: score_rows * topk_cap * 4,
            // DSA error, sampled IDs and one route record per target or draft layer.
            topk_err: (1 + verify + spec.num_layers * top * verify) * 4,
            attn_partial,
            lat_in: tile * lat * 4,
            lat_out: tile * lat * 4,
            moe_logits: tile * e * 4,
            moe_ids: tile * top * 2,
            moe_weights: tile * top * 4,
            moe_xq8: either(tile * (lat / 32) * 36, tile * lat * 2),
            moe_inter: either(
                tile.min(Q8_TILE) * top * (f_moe / 32) * 36,
                (tile * top).min(HIDDEN) * f_moe * 2,
            ),
            moe_branches: tile * top * lat * 4,
            // A job per expert, and with FP16 one per 256 slots, then the slots.
            moe_slots: (e + if half { (tile * top).div_ceil(256) } else { 0 }) * 24
                + tile * top * 4,
            shared_up: tile * f_max * 4,
            pack_work,
            logits: verify * spec.vocab_size * 4,
            // Carry, target tile, recursive draft state and rollback scratch.
            hidden: if spec.mtp.is_some() {
                (tile + 3) * h * 4
            } else {
                0
            },
            // The keys and values of each attention layer, then its index keys.
            kv_desc: r.attn_layers() * 2 * 24,
            gdp_desc: r.gdp_layers() * 40,
        })
    }

    pub(crate) fn total(&self) -> u64 {
        [
            self.ids,
            self.streams,
            self.cur,
            self.shortcut,
            self.norm,
            self.q,
            self.k,
            self.v,
            self.gate,
            self.alpha,
            self.beta,
            self.g,
            self.q_conv,
            self.k_conv,
            self.v_conv,
            self.gdp_out,
            self.idx_q,
            self.idx_k,
            self.idx_w,
            self.scores,
            self.topk_ids,
            self.topk_err,
            self.attn_partial,
            self.lat_in,
            self.lat_out,
            self.moe_logits,
            self.moe_ids,
            self.moe_weights,
            self.moe_xq8,
            self.moe_inter,
            self.moe_branches,
            self.moe_slots,
            self.shared_up,
            self.pack_work,
            self.logits,
            self.hidden,
            self.kv_desc,
            self.gdp_desc,
        ]
        .into_iter()
        .map(|v| v as u64)
        .sum()
    }
}

/// Distinct Q8 K/V and FP16 index banks. Both stage the same candidate rows.
pub(crate) fn kv_layout(spec: &ModelSpec, ctx: usize, tile: usize) -> Result<[KvRows; 2]> {
    let rules = spec
        .nemochonk_rules
        .as_ref()
        .context("missing nemochonk rules")?;
    let kv = rules.kv_row_bytes(spec.attention.head_dim, spec.attention.kv_heads);
    Ok([
        KvRows::staged(kv, ctx, tile, 0)?,
        KvRows::staged(rules.idx_row_bytes(), ctx, tile, 0)?,
    ])
}

pub(super) fn overhead(
    spec: &ModelSpec,
    inv: &tiers::Inventory,
    ctx: u64,
    shape: tiers::Tile,
) -> Result<capacity::ModelOverhead> {
    let tile = shape.rows;
    let r = spec
        .nemochonk_rules
        .as_ref()
        .context("missing nemochonk rules")?;
    ensure!(
        ctx > 0 && ctx <= r.context as u64,
        "context exceeds model limit"
    );
    let attn_n = r.attn_layers() as u64;
    let gdp_n = r.gdp_layers() as u64;
    let [data, idx] = kv_layout(spec, usize::try_from(ctx)?, tile)?;
    let total = |bytes: usize| attn_n.checked_mul(bytes as u64).context("KV bank overflow");
    let kv = total(data.live)?;
    let index = total(idx.live)?;
    let pending = total(
        data.pending
            .checked_add(idx.pending)
            .context("pending KV overflow")?,
    )?;
    // Double-buffered live + next GDP state & conv for non-destructive rollback.
    let gdp_live = gdp_n * ((r.gdp_state_floats() + r.gdp_conv_floats()) * 4) as u64;
    let recurrence = gdp_live * (1 + versions(spec, shape.verify) as u64);
    let bufs = Buffers::new(spec, ctx as usize, shape)?;
    let max_pair = inv.triples.iter().copied().max().unwrap_or(0);
    // Two pinned + device Transfer slots sized for one expert pair each.
    let staging = 2 * max_pair;
    // Pointer tables (up + down u64 per expert per MoE layer).
    let routing = (r.moe_layers() * spec.num_experts() * 16) as u64;
    let scratch = bufs.total();
    // Host checkpoint stores live KV + live IdxK + live GDP state & conv.
    let checkpoint = kv
        + index
        + gdp_live
        + if spec.mtp.is_some() {
            spec.hidden_size as u64 * 4
        } else {
            0
        };
    Ok(capacity::ModelOverhead {
        tile: tile as u64,
        half: shape.half,
        scratch,
        pending,
        staging,
        checkpoint,
        kv,
        index,
        recurrence,
        ple: 0,
        routing,
        gpu: kv + index + pending + recurrence + scratch + staging + routing,
        host: checkpoint
            + staging
            + (tile * spec.top_k() * 6).next_multiple_of(4) as u64
            + bufs.topk_err as u64
            + TRANSFER_BUF
            + 4 * (ctx + spec.vocab_size as u64),
    })
}

/// The runtime reads non-expert tensors from VRAM only, so a plan must never
/// displace them to make room for experts.
pub(super) fn require_dense(inv: &tiers::Inventory, workspace: u64, gpu: u64) -> Result<()> {
    let needed = inv
        .layers
        .iter()
        .chain([&inv.globals])
        .try_fold(workspace, |n, &v| n.checked_add(v))
        .context("weight size overflow")?;
    ensure!(
        needed <= gpu,
        "insufficient VRAM for non-expert weights, {} MiB needed, {} MiB available",
        needed.div_ceil(MIB),
        gpu / MIB
    );
    Ok(())
}

/// Host bytes of one layer's expert cache, besides the expert copies.
pub(crate) fn cache_metadata(experts: usize, slots: usize) -> u64 {
    if slots == 0 {
        return 0;
    }
    // Per ID: backing pair, heat, last access, frequency, rank and inverse slot.
    // Slots include loans up to all experts, plus one temporary victim list.
    (experts * (30 + 18 + 2)) as u64
}

/// Choose the plan to load after other programs cut the GPU budget part way
/// through a load. `room` is what the live budget leaves for this plan. `None`
/// keeps the current one, and an error means that no plan fits.
///
/// `place` runs the real planner for a GPU limit, so host RAM, cache copies and
/// dense weights need no separate estimate here. A plan that still fits is only
/// replaced by the one that restores the usual reserve, and never if its size
/// is `fixed` by the user or an earlier cut. A deficit takes the largest plan
/// that leaves the full reserve, or else the one that leaves the most.
#[cfg(any(test, feature = "hip"))]
pub(crate) fn after_cut(
    current: &tiers::ModelPlan,
    room: u64,
    fixed: bool,
    place: impl Fn(u64) -> Result<tiers::ModelPlan>,
) -> Result<Option<tiers::ModelPlan>> {
    const RESERVE: u64 = policy::GpuPressure::MIN_FREE / MIB;
    let planned = current.gpu_required;
    let leave = |mib: u64| place(room.saturating_sub(mib * MIB));
    if planned <= room {
        let keep = fixed || room - planned >= RESERVE * MIB;
        return Ok(if keep { None } else { leave(RESERVE).ok() });
    }
    // Fewer experts in VRAM need more host RAM, so nothing below the full
    // reserve can fit if that does not. Only a cache changes this. A moved
    // expert may have a host copy, and the last slot of a layer frees metadata.
    let cached = current.cache_slots.iter().any(|&n| n > 0);
    let last = if cached { room / MIB } else { RESERVE };
    (RESERVE..=last)
        .chain((1..RESERVE).rev())
        .find_map(|mib| leave(mib).ok())
        .map_or_else(|| leave(0), Ok)
        .map(Some)
        .with_context(|| {
            format!(
                "the live GPU budget has room for {} MiB of a {} MiB plan and no smaller plan fits",
                room / MIB,
                planned / MIB
            )
        })
}

/// Places one model for the memory available when a load starts, or during it.
#[cfg(feature = "hip")]
pub(crate) struct Planner<'a> {
    spec: &'a ModelSpec,
    inventory: tiers::Inventory,
    ctx: u64,
    percent: usize,
    limits: Option<&'a Limits>,
    /// Taken before the first load, when this model holds no memory.
    readings: Value,
    gpu: u64,
    mapped: bool,
}

#[cfg(feature = "hip")]
impl<'a> Planner<'a> {
    pub fn new(
        source: &'a dyn spud_reference::WeightSource,
        ctx: usize,
        limits: Option<&'a Limits>,
    ) -> Result<Self> {
        tiers::check_nemochonk(source)?;
        let (readings, total, free, _) = live()?;
        Ok(Self {
            spec: source.spec(),
            inventory: tiers::Inventory::from_source(source)?,
            ctx: ctx as u64,
            percent: tiers::cache_percent(source.spec(), false)?,
            limits,
            gpu: gpu_cap(total, limits.and_then(|l| l.gpu_mib))?.min(free),
            mapped: readings["mapped_host"] == true,
            readings,
        })
    }
    #[cfg(feature = "matrix-trial")]
    pub fn account_staged(&mut self, bytes: u64, baseline: u64) {
        if bytes == 0 {
            return;
        }
        let read = |key: &str| self.readings[key].as_u64().unwrap_or(0);
        let shared = read("dxgi_shared_used");
        let free = read("host_free")
            .saturating_add(bytes)
            .min(read("host_total"));
        self.readings["host_free"] = free.into();
        self.readings["dxgi_shared_used"] = shared.saturating_sub(bytes).max(baseline).into();
    }
    pub fn first(&self) -> Result<tiers::ModelPlan> {
        let read = |key: &str| self.readings[key].as_u64().unwrap_or(0);
        self.place(self.budget(self.gpu, read("host_free"), read("dxgi_shared_budget"))?)
    }
    /// What a load may use. `host_free` includes the RAM that the current
    /// attempt gives back. The non-local usage is this process's own, so the
    /// first reading holds for every attempt and only the budget can change.
    pub fn budget(&self, gpu: u64, host_free: u64, shared: u64) -> Result<tiers::Budget> {
        let host = match self.limits {
            Some(l) => l.host_available(host_free, 0)?,
            None => host_free.saturating_sub(DEFAULT_HOST_HEADROOM_MIB * MIB),
        };
        let mapped = if self.mapped {
            let mut readings = self.readings.clone();
            readings["dxgi_shared_budget"] = json!(shared);
            shared_limit(
                &readings,
                host,
                self.limits.and_then(|l| l.mapped_mib),
                None,
            )?
        } else {
            0
        };
        Ok(tiers::Budget { gpu, mapped, host })
    }
    pub fn place(&self, budget: tiers::Budget) -> Result<tiers::ModelPlan> {
        let (spec, inv, ctx) = (self.spec, &self.inventory, self.ctx);
        // An automatic tile may shrink with the budget.
        if let Some(l) = self.limits.filter(|l| l.ctx == ctx) {
            return Ok(tiers::place_auto(spec, inv, l, budget, false, self.percent)?.0);
        }
        let tile = tile(self.limits, ctx);
        tiers::place_with_cache(spec, inv, ctx, budget, false, tile, self.percent)
    }
    /// The same plan with its mapped experts pageable, for this and every
    /// later attempt. It needs the same memory, so no new reading is taken.
    pub fn unmap(&mut self, plan: &tiers::ModelPlan) -> Result<tiers::ModelPlan> {
        self.mapped = false;
        self.place(tiers::Budget {
            gpu: plan.gpu_required,
            mapped: 0,
            host: plan.host_required,
        })
    }
}

#[cfg(test)]
mod tests;
