//! Compute memory reservations, expert placement and the largest context that fits.
use super::*;

impl Reserve {
    // One partially accumulated FP32 index key per Qwen4 attention layer.
    // This tail belongs to both the index reservation and the mutable
    // checkpoint. It is allocated once.
    pub(crate) const PENDING: u64 = 10 * 128 * 4;

    pub(crate) fn mutable_bytes(&self) -> u64 {
        self.recurrence + self.convolution + Self::PENDING
    }

    pub(super) fn new(ctx: u64, chunk: u64, threads: u64) -> Self {
        let batch = ctx.min(chunk).min(MAX_TILE);
        // Charge full-width simultaneous FP32 stream, mix, QKV, MoE,
        // output and attention scratch. Index score batches fit the remaining space.
        let per_token = 4 * (2 * 8192 + 2048 + 12288 + 4096 + 9 * (2 * 512 + 2048) + 16 * 2051);
        // Above 4K cap the score batch, leaving 13,056 live input floats,
        // 27,712 MoE floats and 4,608 packed floats per token. Attention's
        // 16,008 floats and bounded score batches alias MoE scratch.
        // Preserve the previous reservation for all existing <=4K controls.
        let large = if batch > 4096 {
            (batch * 46080).max(4096 * 49152)
        } else {
            batch * 49152
        };
        let gpu_scratch = (batch * per_token).min(512 * per_token).max(large * 4)
            + 4 * VOCAB
            + ctx.div_ceil(4) * 8
            + 16 * MIB;
        // Pinned inputs, scores, all eight host outputs, mix weights and
        // slots, plus room for route sorting and PLE row indices.
        // Include process and HIP host overhead observed during resident loads.
        let host_scratch =
            1536 * MIB + threads * MIB + batch * (EXCHANGE_FLOATS * 4 + 1024) + ctx * 4;
        Self {
            prefill_tile: batch,
            kv_q8: 10 * ctx * KvValue::Q8.row_bytes() as u64,
            basin_host: 0,
            kv_q4: 0,
            kv_nvfp4: 0,
            index: Self::PENDING * (ctx / 4 + 1),
            recurrence: 30 * 32 * 128 * 128 * 4,
            convolution: (30 * 3 + 9) * 8192 * 4,
            gpu_scratch,
            expert_staging: 0,
            host_staging: 0,
            host_scratch,
            vision_host: 0,
            ple_cache_and_staging: 64 * MIB,
            mtp_weights: 0,
            mtp_cache: 0,
            verify_states: 0,
            #[cfg(feature = "dflash-eval")]
            dflash_gpu: 0,
        }
    }

    pub fn mtp_gpu(&self) -> u64 {
        let bytes = self.mtp_weights + self.mtp_cache + self.verify_states;
        #[cfg(feature = "dflash-eval")]
        let bytes = bytes + self.dflash_gpu;
        bytes
    }
}

impl Planner<'_> {
    pub(super) fn place(&self, ctx: u64) -> Placement {
        self.place_with_kv(ctx, false)
    }
    pub(super) fn place_with_kv(&self, ctx: u64, paged: bool) -> Placement {
        let chunk = if self.kernels.stream_experts {
            self.chunk
        } else {
            self.chunk.min(512)
        };
        let mut r = Reserve::new(ctx, chunk, self.threads);
        if self.weights.vision_on_disk != 0 {
            r.vision_host = VISION_HOST;
            r.host_scratch += r.vision_host;
        }
        match self.kernels.kv_v {
            KvValue::Q8 if paged => {
                r.kv_q8 = basin::gpu(ctx);
                r.basin_host = basin::host(ctx);
                r.host_scratch += r.basin_host;
            }
            KvValue::Q8 => {}
            KvValue::Q4 => {
                r.kv_q8 /= 2;
                r.kv_q4 = 10 * ctx * KvValue::Q4.row_bytes() as u64 - r.kv_q8;
            }
            KvValue::Nvfp4 => {
                r.kv_q8 = 0;
                r.kv_nvfp4 = 10 * ctx * KvValue::Nvfp4.row_bytes() as u64;
            }
        }
        if self.weights.ngram || self.weights.active_mtp != 0 {
            let width = if self.weights.wide_draft { 6 } else { 3 };
            r.verify_states = width * r.mutable_bytes();
        }
        if self.weights.ngram {
            r.host_scratch += NGRAM_BYTES;
        }
        if self.weights.active_mtp != 0 {
            r.mtp_weights = self.weights.active_mtp;
            r.mtp_cache = ctx * KvValue::Q8.row_bytes() as u64 + r.index / 10;
            // Keep the original host headroom for MTP and draft staging
            // even though shifted residuals now stay on device.
            r.host_scratch += r.prefill_tile * 8192 * 4 + (10 * MIB);
        }
        #[cfg(feature = "dflash-eval")]
        if let Some(bytes) = self.weights.dflash {
            r.dflash_gpu = crate::resident::dflash::gpu_bytes(bytes, r.prefill_tile);
            r.verify_states = crate::resident::dflash::WIDTH as u64 * r.mutable_bytes();
            r.host_scratch += crate::resident::dflash::HOST_BYTES;
        }
        if self.kernels.rdna4 {
            r.host_scratch += EXCHANGE_FLOATS * 4;
        }
        if self.kernels.device_routing {
            // The host slabs replace the pageable expert bytes below. Allow
            // one 64 KiB allocation granule per slab and one for status.
            r.host_scratch += (40 * 3 + 1) * 65536;
            r.gpu_scratch += COUNT as u64;
        }
        // One non-reference layer is enough to need the shared staging ring.
        let mixed = self.kernels.cpu_short_tiles && self.weights.mixed_experts;
        if self.kernels.stream_experts
            && stage_tile(r.prefill_tile, self.kernels.cpu_short_tiles, mixed)
        {
            let bytes = stage_bytes(
                r.prefill_tile as usize,
                self.weights.largest_triple as usize,
                self.kernels.stage_triples(),
            ) as u64;
            let rings = (self.kernels.stage_slots() / STAGE_SLOTS) as u64;
            let bytes = bytes * rings;
            r.expert_staging = bytes;
            r.gpu_scratch += bytes;
            r.host_staging = if self.kernels.device_routing && !self.kernels.host_gather {
                stage_bytes(r.prefill_tile as usize, 0, self.kernels.stage_triples()) as u64 * rings
            } else {
                bytes
            };
            // Next tile's decoded host activations. Page cache and read
            // buffers remain shared with the demand reader.
            r.host_scratch += r.host_staging + r.prefill_tile * 2048 * 4;
            if self.kernels.prefill_loan {
                r.host_scratch += workspace::prompt_host_extra(r.prefill_tile);
            }
        }
        let fixed_gpu = self.weights.decoder - self.weights.mapped_embedding
            + r.kv_q8
            + r.kv_q4
            + r.kv_nvfp4
            + r.index
            + r.recurrence
            + r.convolution
            + r.gpu_scratch
            + r.mtp_gpu();
        let space = self.budget.gpu_available.saturating_sub(fixed_gpu);
        let gpu_experts = self
            .fixed
            .unwrap_or_else(|| memory::fit_prefix(&self.weights.prefix, space));
        let gpu_expert_bytes = self.weights.prefix[gpu_experts];
        let gpu_required = fixed_gpu + gpu_expert_bytes;
        let host_required = self.weights.experts - gpu_expert_bytes
            + self.weights.mapped_embedding
            + r.host_scratch
            + r.ple_cache_and_staging;
        let mut placement = Placement {
            shared_required: 0,
            shared_deficit: 0,
            weight_tiers: tiers::Bytes::default(),
            expert_tiers: Vec::new(),
            shared_weight_limit: 0,
            spill_device: 0,
            spill_host: 0,
            layer_slots: None,
            #[cfg(feature = "matrix-trial")]
            startup: Vec::new(),
            #[cfg(feature = "matrix-trial")]
            parallel_load: false,
            mapped_embedding: self.weights.mapped_embedding,
            ngram: self.weights.ngram,
            ple_queue_depth: DEFAULT_PLE_DEPTH,
            mirror_from: None,
            balance: None,
            kernels: self.kernels,
            cpu_activations: self.cpu_activations,
            reserve: r,
            gpu_experts,
            cpu_experts: COUNT - gpu_experts,
            gpu_expert_bytes,
            gpu_required,
            host_required,
            gpu_deficit: gpu_required.saturating_sub(self.budget.gpu_available),
            host_deficit: host_required.saturating_sub(self.budget.host_available),
        };
        // All probes (including largest_fit and automatic tuning) must pay
        // for the very same staging buffers as the final allocation.
        if let Some(shared) = self.weights.shared {
            placement.price_tiers(self, shared);
        }
        placement
    }

    pub(super) fn largest_fit(&self, requested: u64) -> u64 {
        let (mut low, mut high) = (0, requested);
        while low < high {
            let mid = (low + high).div_ceil(2);
            if self.place(mid).fits() {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        low
    }
}

#[cfg(feature = "hip")]
impl Placement {
    // The post-load extension is a single owned PLE charge, also covered
    // by shadow's ple_cache_and_staging row and runtime allocation audit.
    pub(crate) fn charge_ple_cache(&mut self, spare: u64, extra: u64) -> Result<u64> {
        let remaining = spare
            .checked_sub(extra)
            .context("PLE extension exceeds available RAM")?;
        let charge = self
            .reserve
            .ple_cache_and_staging
            .checked_add(extra)
            .context("PLE extension overflow")?;
        let host = self
            .host_required
            .checked_add(extra)
            .context("host capacity overflow")?;
        self.reserve.ple_cache_and_staging = charge;
        self.host_required = host;
        Ok(remaining)
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct ModelOverhead {
    pub tile: u64,
    /// Whether the scratch has room for FP16 prompts.
    #[serde(skip)]
    #[cfg_attr(not(feature = "hip"), allow(dead_code))]
    pub half: bool,
    pub scratch: u64,
    pub pending: u64,
    pub staging: u64,
    pub checkpoint: u64,
    pub kv: u64,
    pub index: u64,
    pub recurrence: u64,
    pub ple: u64,
    pub routing: u64,
    pub gpu: u64,
    pub host: u64,
}
pub(super) fn model_overhead(
    spec: &spud_format::ModelSpec,
    ctx: u64,
    cpu: bool,
    shape: tiers::Tile,
) -> Result<ModelOverhead> {
    let tile = shape.rows as u64;
    use spud_format::LayerKind::*;
    ensure!((1..=1_048_576).contains(&ctx));
    let mut positions = 0u64;
    let (mut sparse, mut delta) = (0u64, 0u64);
    for layer in &spec.layer_kinds {
        match layer {
            DeltaNet => delta += 1,
            SparseAttention => {
                sparse += 1;
                positions += ctx;
            }
            SlidingWindowAttention { window } => positions += ctx.min(*window as u64),
            GlobalAttention => positions += ctx,
        }
    }
    let width = (spec.attention.kv_heads * spec.attention.head_dim) as u64;
    let row = if cpu {
        width * 8
    } else {
        2 * (width + 2 * width.div_ceil(32))
    };
    let kv = positions.checked_mul(row).context("KV overflow")?;
    let index = sparse * 512 * (1 + ctx / 4);
    let recurrence = delta * (32 * 128 * 128 + 3 * 8192) * 4;
    let ple = if spec.ple.is_some() { 64 * MIB } else { 0 };
    let routing = workspace::routing_bytes(spec) as u64;
    let scratch = (spec.hidden_size as u64 * 20 + spec.vocab_size as u64 + ctx) * 4;
    if let Some(rules) = &spec.dense_rules
        && !cpu
    {
        ensure!(
            ctx <= rules.context as u64,
            "requested context exceeds model limit"
        );
        ensure!((1..=ctx).contains(&tile));
        let mut kv = 0u64;
        let mut pending = 0u64;
        for (bytes, window) in super::transformer::kv_layout(spec)? {
            let rows = KvRows::staged(bytes, ctx as usize, shape.rows, window)?;
            kv = kv.checked_add(rows.live as u64).context("KV overflow")?;
            pending = pending
                .checked_add(rows.pending as u64)
                .context("pending KV overflow")?;
        }
        let scratch = super::transformer::buffers(spec, shape)?
            .iter()
            .sum::<usize>() as u64;
        // One host checkpoint protects the previous prompt during a cancelled
        // replacement. The upload scratch is bounded independently of the file.
        let checkpoint = kv;
        return Ok(ModelOverhead {
            tile,
            half: shape.half,
            kv,
            index,
            recurrence,
            ple,
            routing,
            scratch,
            pending,
            staging: 0,
            checkpoint,
            gpu: kv + scratch + pending,
            host: checkpoint + tiers::TRANSFER + 4 * (ctx + spec.vocab_size as u64),
        });
    }
    let working = kv + index + recurrence + routing + scratch;
    Ok(ModelOverhead {
        tile,
        half: false,
        scratch,
        pending: 0,
        staging: 0,
        checkpoint: 0,
        kv,
        index,
        recurrence,
        ple,
        routing,
        gpu: if cpu { 0 } else { working },
        host: ple + 128 * MIB + if cpu { working } else { 0 },
    })
}
