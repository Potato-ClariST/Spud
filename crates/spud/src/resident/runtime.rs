use super::*;
impl Runtime {
    pub(super) fn load(
        mut gpu: Gpu,
        pack: &dyn spud_reference::WeightSource,
        p: &plan::Placement,
        ctx: usize,
        threads: usize,
    ) -> Result<Self> {
        let spec = pack.spec();
        ensure!(
            spec.is_qwen4()
                && spec.compact_experts()
                && spec.top_k() == spud_format::families::qwen4::TOP_K,
            "unsupported HIP kernel geometry"
        );
        let quantized = p.cpu_activations == plan::CpuActivations::Q8K;
        ensure!(!quantized || cpu::simd(), "Q8_K needs AVX2, FMA and F16C");
        let spans = plan::workspace::Workspace::partition(&p.reserve, p.kernels)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        // Replay builds can isolate allocation order at equal GPU usage.
        let early = cfg!(feature = "replay") && std::env::var_os("SPUD_TEST_DRAFT_FIRST").is_some();
        let draft_slab = (early && p.reserve.mtp_weights > 0)
            .then(|| gpu.alloc(p.reserve.mtp_weights as usize))
            .transpose()?;
        if draft_slab.is_some() {
            eprintln!("Replay: reserved draft weights first");
        }
        p.check_live_shared(&hip::readings()?)?;
        if p.has_spill() {
            gpu.spill = Some(spill::Ring::new(&mut gpu, p.spill_device as usize)?);
        }
        let mut weights = Weights::load(pack, p, &mut gpu)?;
        let prompt_pool = p.kernels.prefill_loan
            && p.kernels.kv_v == plan::KvValue::Q8
            && p.reserve.prefill_tile < plan::MAX_TILE
            && !p.has_spill();
        let (cache, prompt_pool) =
            Cache::allocate(&mut gpu, &p.reserve, ctx, p.kernels.kv_v, prompt_pool)?;
        let scratch = gpu.alloc(p.reserve.gpu_scratch as usize)?;
        let replica_pool = p
            .balance
            .filter(|s| s.dedicated_bytes != 0)
            .map(|s| gpu.alloc(s.dedicated_bytes as usize))
            .transpose()?;
        ensure!(
            gpu.bytes as u64 - draft_slab.map_or(0, Span::size) as u64 + p.reserve.mtp_gpu()
                == p.gpu_required,
            "GPU placement mismatch"
        );
        let tile = p.reserve.prefill_tile as usize;
        if p.kernels.rdna4 {
            #[cfg(feature = "matrix-trial")]
            {
                gpu.policy.decode = crate::ops::decode::Trial::from_env(false)?;
            }
            gpu.quant = Some(scratch.part(spans.quant.offset, spans.quant.bytes));
            gpu.policy.scan = !p.kernels.fp32_scan;
            gpu.policy.prompt16 = !p.kernels.q8_prompt;
            gpu.policy.packed_kv = p.kernels.packed_kv;
            gpu.policy.wide_experts = p.kernels.wide_experts;
            gpu.policy.cpu_experts = p.kernels.cpu_experts;
            gpu.policy.cpu_short_tiles = p.kernels.cpu_short_tiles;
            gpu.policy.compact_routing = p.kernels.compact_routing;
            gpu.policy.gpu_prompt_groups = p.kernels.gpu_prompt_groups;
            gpu.policy.gpu_prompt_softmax = p.kernels.gpu_prompt_softmax;
            gpu.policy.early_stage = p.kernels.early_stage;
            gpu.policy.stage_triples = p.kernels.stage_triples();
            gpu.policy.host_gather = p.kernels.host_gather;
            gpu.policy.fused_decode = p.kernels.fused_decode;
            gpu.policy.single_scores = p.kernels.fused_decode;
            gpu.policy.wmma_scores = p.kernels.wmma_scores;
        }
        let routing = if p.kernels.device_routing {
            ensure!(
                gpu.policy.fused_decode,
                "device routing requires fused RDNA4 decode"
            );
            let routing_table = scratch.part(spans.routing.offset, spans.routing.bytes);
            for (i, layer) in weights.layers.iter_mut().enumerate() {
                layer.prepare_decode(routing_table.part(256 * i, 256))?;
            }
            Some(Exchange::map(spec.num_layers * 3 * 8)?)
        } else {
            None
        };
        let stage = spans.expert_staging;
        let stream = if stage.bytes > 0 {
            let stage = scratch.part(stage.offset, stage.bytes);
            Some(stream::Stream::with_slots(
                spans.stage_slots,
                stage,
                p.reserve.host_staging as usize,
            )?)
        } else {
            None
        };
        // Mtp::load removes its persistent tail before the first target call.
        let scratch = scratch.part(0, spans.working.bytes + spans.mtp_tail.bytes);
        let pinned = Exchange::new(tile, p.kernels.rdna4)?;
        let mut ple = ple::Reader::open(pack).context("opening overlapped PLE reader")?;
        ple.depth = p.ple_queue_depth;
        gpu.sync()?;
        Ok(Self {
            prompt_pool,
            prompt_work: None,
            stream,
            gpu,
            weights,
            draft_slab,
            #[cfg(feature = "dflash-eval")]
            draft_taps: None,
            cache,
            scratch,
            pinned,
            pool,
            ple: Some(ple::Pipeline::new(ple)),
            quantized,
            route_counts: None,
            cpu_calls: 0,
            gpu_calls: 0,
            tile,
            overflow_triples: 0,
            routing,
            mapped_histogram: [0; 9],
            mapped_bytes: 0,
            window_cache: false,
            cache_stats: residency::WindowStats::default(),
            heat: None,
            loan: None,
            rolling_experts: false,
            balance: p.balance,
            replica_pool,
            draft_space: None,
            dynamic: residency::Dynamic::default(),
            sampled_rows: None,
            top20_temperature: None,
            text_generation: false,
        })
    }
}

impl Cache {
    fn allocate(
        gpu: &mut Gpu,
        r: &plan::Reserve,
        ctx: usize,
        values: plan::KvValue,
        prompt_pool: bool,
    ) -> Result<(Self, Option<Span>)> {
        let bytes = plan::KvRows::append(values.row_bytes(), ctx)?.live;
        let paged = r.basin_host != 0;
        let (basin, bytes, total) = if paged {
            ensure!(values == plan::KvValue::Q8 && values.row_bytes() == plan::basin::ROW);
            (
                Some(gpu::basin::Basin::new(gpu, ctx)?),
                plan::basin::LOCAL * plan::basin::ROW,
                plan::basin::gpu(ctx as u64) as usize,
            )
        } else {
            (
                None,
                bytes,
                bytes.checked_mul(10).context("target KV size overflow")?,
            )
        };
        let prompt_pool = prompt_pool && !paged;
        ensure!(
            total as u64 == r.kv_q8 + r.kv_q4 + r.kv_nvfp4,
            "target cache reservation mismatch"
        );
        let pool = prompt_pool
            .then(|| gpu.alloc(plan::workspace::PROMPT_BANKS * bytes))
            .transpose()?;
        let rec = r.recurrence as usize;
        let conv = r.convolution as usize;
        let pending = plan::Reserve::PENDING as usize;
        let mutable = gpu.alloc(r.mutable_bytes() as usize)?;
        mutable.clear()?;
        let mut kv = Vec::with_capacity(10);
        if let Some(span) = pool {
            ensure!(span.size() == plan::workspace::PROMPT_BANKS * bytes);
            kv.extend((0..plan::workspace::PROMPT_BANKS).map(|i| span.part(i * bytes, bytes)));
        }
        while kv.len() < 10 {
            kv.push(gpu.alloc(bytes)?);
        }
        let blocks = if ctx < 4 {
            mutable.part(0, 0)
        } else {
            gpu.alloc(r.index as usize - pending)?
        };
        Ok((
            Self {
                values,
                basin,
                mutable: Some(mutable),
                recurrence: mutable.part(0, rec),
                conv: mutable.part(rec, conv),
                pending: mutable.part(rec + conv, pending),
                kv,
                blocks: Some(blocks),
                ctx,
                #[cfg(test)]
                fp32: false,
                #[cfg(test)]
                selection: None,
                #[cfg(test)]
                details: None,
            },
            pool,
        ))
    }
}
