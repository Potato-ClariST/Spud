//! Materialize a checked Nano placement on one device.
use super::*;

impl Runtime {
    pub(super) fn allocate(
        source: &dyn WeightSource,
        ctx: usize,
        room: &mut budget::Room<'_>,
        start: Instant,
    ) -> Result<Self> {
        let spec = source.spec();
        let plan = room.plan;
        let r = spec
            .nemochonk_rules
            .as_ref()
            .context("missing nemochonk rules")?;
        let mut gpu = Gpu::open_dense()?;
        #[cfg(feature = "matrix-trial")]
        {
            use crate::resident::weights::quant::MoeSchedule;
            if MoeSchedule::enabled()
                && spec.mtp.is_none()
                && plan.draft_gpu == 0
                && MoeSchedule::nano(source.inventory())
            {
                MoeSchedule::Nano.install(&mut gpu)?;
            } else {
                gpu.policy.decode = crate::ops::decode::Trial::from_env(false)?;
            }
        }
        let tile = usize::try_from(plan.overhead.tile)?;
        #[cfg(feature = "dflash-eval")]
        ensure!(
            room.draft.is_none() || tile >= 3,
            "Nano DFlash2 requires three verification rows"
        );
        let half = plan.overhead.half;
        gpu.policy.prompt16 = half;
        let verify = plan.lookup_bytes != 0 || plan.draft_gpu != 0;
        let work = Scratch::new(
            &mut gpu,
            spec,
            ctx,
            Tile {
                rows: tile,
                half,
                verify,
            },
        )?;
        let [data, index] = plan::nemochonk::kv_layout(spec, ctx, tile)?;
        let versions = plan::nemochonk::versions(spec, verify);
        let mut kv_caches = Vec::new();
        let mut idx_caches = Vec::new();
        let mut gdp_states = Vec::new();
        let mut attn_map = vec![usize::MAX; spec.num_layers];
        let mut gdp_map = vec![usize::MAX; spec.num_layers];
        let s_floats = r.gdp_state_floats();
        let c_floats = r.gdp_conv_floats();
        for (i, layer) in r.layers.iter().enumerate() {
            if layer.is_gdp {
                gdp_map[i] = gdp_states.len();
                let st = gdp::State {
                    live_s: gpu.alloc(s_floats * 4)?,
                    next_s: gpu.alloc(versions * s_floats * 4)?,
                    live_conv: gpu.alloc(c_floats * 4)?,
                    next_conv: gpu.alloc(versions * c_floats * 4)?,
                    s_floats,
                    conv_floats: c_floats,
                };
                st.live_s.clear()?;
                st.live_conv.clear()?;
                gdp_states.push(st);
            } else {
                attn_map[i] = kv_caches.len();
                kv_caches.push(kv::Cache::allocate(&mut gpu, data)?);
                let idx = kv::Cache::allocate(&mut gpu, index)?;
                idx_caches.push(sparse::IdxCache {
                    live: idx.live,
                    pending: idx.pending,
                });
            }
        }
        let commits: Vec<_> = kv_caches
            .iter()
            .copied()
            .chain(idx_caches.iter().map(|c| c.rows()))
            .collect();
        kv::descriptors(work.kv_desc, &commits)?;
        gdp::descriptors(work.gdp_desc, &gdp_states)?;
        let stage_bytes = usize::try_from(plan.overhead.staging / 2)?;
        let stage = if stage_bytes > 0 {
            let d0 = gpu.alloc(stage_bytes)?;
            let d1 = gpu.alloc(stage_bytes)?;
            let t0 = Transfer::new(d0, stage_bytes, None)?;
            let t1 = Transfer::new(d1, stage_bytes, Some(&t0))?;
            Some([t0, t1])
        } else {
            None
        };
        room.held += plan.overhead.staging;
        #[cfg(feature = "dflash-eval")]
        let flash = room
            .draft
            .map(|(p, rows)| {
                ensure!(rows == 0 || tile <= rows, "insufficient draft capture");
                flash::load(p, &mut gpu, source, ctx, rows, plan.draft_gpu)
            })
            .transpose()?;
        let loaded = placement::load_all(
            source,
            &mut gpu,
            room,
            #[cfg(feature = "matrix-trial")]
            work.moe_slots,
        )?;
        ensure!(
            loaded.weights == plan.weights && gpu.bytes as u64 == plan.gpu_required,
            "nemochonk allocation mismatch (allocated {} vs planned {})",
            gpu.bytes,
            plan.gpu_required
        );
        let mut journal = Vec::new();
        let jlen = usize::try_from(plan.overhead.checkpoint)?;
        journal.try_reserve_exact(jlen)?;
        journal.resize(jlen, 0);
        room.held += plan.overhead.checkpoint;
        room.check(&gpu)?;
        let mailbox = crate::resident::gpu::RouteMailbox::new(tile * spec.top_k())?;
        // Nothing below may fail. An error would restart the load after its
        // peaks were taken and its startup line was printed.
        let peaks = std::mem::take(room.peaks);
        placement::log_startup(start, ctx, loaded.weights, gpu.bytes, plan, &peaks);
        Ok(Self {
            mailbox: std::cell::RefCell::new(mailbox),
            stage,
            _embeddings: loaded.embeddings,
            globals: loaded.globals,
            layers: loaded.layers,
            #[cfg(feature = "matrix-trial")]
            committed: None,
            kv_caches,
            idx_caches,
            commits,
            gdp_states,
            attn_map,
            gdp_map,
            full: None,
            #[cfg(feature = "dflash-eval")]
            flash,
            versions,
            borrowed: 0,
            loan_end: None,
            online: 0,
            record: vec![0; work.topk_err.size() / 4],
            work,
            spec: spec.clone(),
            position: 0,
            ctx,
            tile,
            checks: GuardClock::default(),
            headroom: room.headroom,
            journal,
            peaks,
            traffic: Default::default(),
            breakdown: Breakdown {
                enabled: std::env::var_os("SPUD_PROFILE_NEMOCHONK").is_some(),
                ..Default::default()
            },
            weights_summary: loaded.weights,
            gpu,
        })
    }
}
