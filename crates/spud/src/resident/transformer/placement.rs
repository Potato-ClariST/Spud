//! One contiguous weight owner per layer. Overflow layers share a
//! synchronized device staging slab sized for the largest layer.
use super::*;
use crate::{
    plan::{
        GpuPressure, Limits,
        tiers::{self, LayerTier, ModelPlan},
    },
    resident::gpu::{HostWeights, PinExhausted},
};
use serde_json::json;
use spud_format::Tensor;
use std::{collections::HashMap, time::Instant};

pub(super) struct Group {
    matrices: HashMap<String, Matrix>,
    host: Option<(HostWeights, Span)>,
}
impl std::ops::Index<&str> for Group {
    type Output = Matrix;
    fn index(&self, name: &str) -> &Matrix {
        &self.matrices[name]
    }
}
impl Group {
    pub(super) fn repack(&self, g: &mut Gpu, decode: bool) -> Result<()> {
        use spud_format::layout::Encoding::*;
        ensure!(self.host.is_none());
        for m in self.matrices.values() {
            let size = match m.enc {
                IQ3_XXS => 98,
                IQ2_S => 82,
                _ => continue,
            };
            if !m.n.is_multiple_of(4) || !m.data.size().is_multiple_of(32 * size) {
                continue;
            }
            let key = u64::from(m.data);
            if g.packed_iq.contains(&key) == decode {
                continue;
            }
            g.launch(
                c"iq_repack",
                m.data.size() / (32 * size),
                256,
                &mut [
                    m.data.into(),
                    (size as u32).into(),
                    u32::from(!decode).into(),
                ],
            )?;
            if decode {
                g.packed_iq.insert(key);
            } else {
                g.packed_iq.remove(&key);
            }
        }
        Ok(())
    }
    pub(super) fn staged(&self) -> bool {
        self.host.is_some()
    }

    /// With no competing staged layers the staging slab itself is a replica.
    pub(super) fn keep_stage(
        &self,
        uploads: Option<&std::cell::RefCell<super::super::gpu::WeightUploads>>,
    ) -> Result<Self> {
        ensure!(self.staged());
        self.stage(uploads)?;
        Ok(Self {
            matrices: self.matrices.clone(),
            host: None,
        })
    }

    /// Copy complete staged layers only. A miss leaves the original shared
    /// upload slab in use. Sort large FFN matrices first for deterministic fit.
    pub(super) fn replica(&self, pool: &mut super::super::residency::Pool) -> Result<Option<Self>> {
        let Some((host, stage)) = &self.host else {
            return Ok(None);
        };
        let mut trial = pool.clone();
        let mut order: Vec<_> = self.matrices.iter().collect();
        order.sort_unstable_by_key(|(key, m)| (std::cmp::Reverse(m.data.size()), *key));
        let mut matrices = HashMap::new();
        for (key, m) in order {
            let Some(data) = trial.take(m.data.size()) else {
                return Ok(None);
            };
            matrices.insert(key.clone(), Matrix { data, ..*m });
        }
        for (key, m) in &matrices {
            let start = (u64::from(self[key].data) - u64::from(*stage)) as usize;
            m.data.upload(&host[start..start + m.data.size()])?;
        }
        *pool = trial;
        Ok(Some(Self {
            matrices,
            host: None,
        }))
    }
    pub fn optional(&self, name: &str) -> Option<Span> {
        self.matrices.get(name).map(|m| m.data)
    }
    pub fn stage(
        &self,
        uploads: Option<&std::cell::RefCell<super::super::gpu::WeightUploads>>,
    ) -> Result<()> {
        if let Some((bytes, dst)) = &self.host {
            // The prior layer and staged transfers share the compute stream.
            // HIP cannot keep a pageable layer pinned for DMA across turns.
            // Bound its transfers with the same two 4 MiB slots as the loader.
            if bytes.pinned() {
                dst.upload(&bytes[..])?;
            } else {
                let mut transfer = uploads.context("missing pageable slots")?.borrow_mut();
                let mut src = &bytes[..];
                transfer.append(&mut src, *dst, 0, bytes.len())?;
                transfer.finish()?;
            }
        }
        Ok(())
    }
}
struct Loader<'a> {
    source: &'a dyn WeightSource,
    transfer: Vec<u8>,
    stage: Option<Span>,
    headroom: u64,
    peaks: Peaks,
    weights: tiers::Bytes,
    // The allocation audit includes alignment. Placement reports tensor bytes only.
    payload: tiers::Bytes,
}
impl Loader<'_> {
    fn load(&mut self, gpu: &mut Gpu, tensors: &[&Tensor], tier: LayerTier) -> Result<Group> {
        let size = tensors.iter().try_fold(0usize, |sum, t| -> Result<usize> {
            sum.checked_add(usize::try_from(crate::plan::slab_stride(t.stored_bytes)?)?)
                .context("weight slab too large")
        })?;
        let live = guard(self.headroom)?;
        self.peaks.update(&live);
        let budget = tiers::Budget::live(&live, self.headroom);
        let mut host = None;
        let space = match tier {
            LayerTier::Vram => {
                ensure!(
                    size as u64 <= budget.room(tier),
                    "local weight reserve exceeded"
                );
                self.weights.vram += size as u64;
                gpu.alloc(size)?
            }
            LayerTier::Mapped | LayerTier::Pageable => {
                ensure!(
                    budget.room(LayerTier::Pageable) >= size as u64,
                    "host weight reserve exceeded"
                );
                let mapped = tier == LayerTier::Mapped;
                if mapped {
                    ensure!(
                        budget.room(tier) >= size as u64,
                        "non-local weight reserve exceeded"
                    );
                    self.weights.mapped += size as u64;
                } else {
                    self.weights.pageable += size as u64;
                }
                let space = self.stage.context("missing layer staging")?.part(0, size);
                host = Some((HostWeights::new(size, mapped)?, space));
                space
            }
        };
        let mut offset = 0;
        let mut matrices = HashMap::new();
        for &t in tensors {
            self.payload.add(tier, t.stored_bytes)?;
            let len = t.stored_bytes as usize;
            let data = space.part(offset, len);
            for off in (0..len).step_by(self.transfer.len()) {
                let n = self.transfer.len().min(len - off);
                let pos = t.offset + off as u64;
                if let Some((bytes, _)) = &mut host {
                    self.source
                        .read_range(pos, &mut bytes[offset + off..offset + off + n])?;
                } else {
                    self.source.read_range(pos, &mut self.transfer[..n])?;
                    data.part(off, n).upload(&self.transfer[..n])?;
                }
            }
            let key = t
                .name
                .strip_prefix("blk.")
                .and_then(|s| s.split_once('.'))
                .map_or(t.name.as_str(), |(_, s)| s);
            let m = Matrix {
                data,
                enc: t.encoding,
                k: t.dims[0] as usize,
                n: t.dims.get(1).copied().unwrap_or(1) as usize,
            };
            ensure!(
                matrices
                    .insert(key.trim_end_matches(".weight").to_owned(), m)
                    .is_none()
            );
            offset += crate::plan::slab_stride(t.stored_bytes)? as usize;
        }
        ensure!(offset == size);
        Ok(Group { matrices, host })
    }
}

impl Runtime {
    pub fn load(source: &dyn WeightSource, ctx: usize) -> Result<Self> {
        Self::configured(source, ctx, None)
    }
    pub fn configured(
        source: &dyn WeightSource,
        ctx: usize,
        limits: Option<&Limits>,
    ) -> Result<Self> {
        let headroom = limits.map_or(HEADROOM, |l| l.host_headroom_mib << 20);
        let plan = tiers::dense_plan(source, ctx, limits, false)?;
        let mut rt = match Self::allocate(source, ctx, headroom, plan) {
            Err(e) if e.is::<PinExhausted>() => {
                eprintln!("Mapping failed. Replanning dense host layers as pageable.");
                Self::allocate(
                    source,
                    ctx,
                    headroom,
                    tiers::dense_plan(source, ctx, limits, true)?,
                )
            }
            other => other,
        }?;
        let fixed = rt.repack;
        rt.repack = fixed && !limits.is_some_and(|l| l.ngram);
        #[cfg(feature = "dflash-eval")]
        if limits.is_some_and(|l| l.draft_gpu != 0) {
            rt.repack = false;
            rt.graph_enabled = false;
        }
        if rt.repack {
            for group in &rt.layers {
                group.repack(&mut rt.gpu, true)?;
            }
        }
        Ok(rt)
    }
    fn allocate(
        source: &dyn WeightSource,
        ctx: usize,
        headroom: u64,
        plan: ModelPlan,
    ) -> Result<Self> {
        let start = Instant::now();
        let spec = source.spec();
        let rules = spec
            .dense_rules
            .as_ref()
            .context("missing transformer graph")?;
        let fixed = spec.family_id == spud_format::families::muse::ID
            && plan.layers.iter().all(|tier| *tier == LayerTier::Vram);
        let enabled = |key| std::env::var(key).is_ok_and(|v| v == "1");
        let repack = fixed && enabled("SPUD_MUSE_IQ_REPACK");
        let graph_enabled = fixed && enabled("SPUD_MUSE_GRAPH");
        // Only the plain worker may change decode, sampling and KV. The
        // separate projection trial also supports staged native weights.
        #[cfg(feature = "matrix-trial")]
        let trial = fixed
            && !repack
            && !graph_enabled
            && plan.lookup_bytes == 0
            && plan.draft_gpu == 0
            && plan.overhead.staging == 0;
        let mut gpu = Gpu::open_dense()?;
        #[cfg(feature = "matrix-trial")]
        if trial && crate::ops::decode::Trial::portable_default() {
            gpu.policy.matrix = crate::resident::weights::quant::MatrixTrial::portable_muse()?;
            eprintln!("Matrix schedule: Muse gfx1201 bundle4");
        } else if !repack && !graph_enabled {
            gpu.policy.decode = crate::ops::decode::Trial::from_env(trial)?;
        }
        let tile = usize::try_from(plan.overhead.tile)?;
        let half = plan.overhead.half;
        gpu.policy.prompt16 = half;
        let work = Scratch::new(
            &mut gpu,
            spec,
            tiers::Tile {
                rows: tile,
                half,
                verify: false,
            },
            plan.overhead.staging != 0 && plan.draft_gpu != 0,
        )?;
        ensure!(
            gpu.bytes as u64 == plan.overhead.scratch,
            "dense scratch owner mismatch"
        );
        #[cfg(feature = "matrix-trial")]
        let late = trial && enabled("SPUD_BENCH_LATE_KV")
            || gpu.policy.matrix.late
                && plan.overhead.staging == 0
                && plan.lookup_bytes == 0
                && plan.draft_gpu == 0
                && plan.layers.iter().all(|tier| *tier == LayerTier::Vram);
        #[cfg(not(feature = "matrix-trial"))]
        let late = false;
        #[cfg(not(feature = "matrix-trial"))]
        let split = false;
        #[cfg(feature = "matrix-trial")]
        let split =
            late && gpu.policy.decode.split_kv && rules.graph.layers.iter().all(|l| l.dim == 128);
        let make_cache = |gpu: &mut Gpu| -> Result<kv::Store> {
            let layout = crate::plan::transformer::kv_layout(spec)?;
            kv::Store::allocate(gpu, &layout, work.table, ctx, tile, split)
        };
        // Keep the hot weight stream ahead of the long KV reservation on
        // devices where the last allocations can land in shared memory.
        let early = (!late).then(|| make_cache(&mut gpu)).transpose()?;
        let stage = (plan.overhead.staging > 0)
            .then(|| gpu.alloc(plan.overhead.staging as usize))
            .transpose()?;
        let allocated = gpu.bytes;
        ensure!(
            late || allocated as u64 == plan.overhead.gpu,
            "dense memory ownership mismatch"
        );
        let mut loader = Loader {
            source,
            stage,
            headroom,
            peaks: Peaks::default(),
            transfer: vec![0; tiers::TRANSFER as usize],
            weights: Default::default(),
            payload: Default::default(),
        };
        let mut by_layer = vec![Vec::new(); spec.num_layers + 1];
        let mut input_table = None;
        for t in &source.inventory().tensors {
            if plan.mapped_embeddings && t.name == "token_embd.weight" {
                ensure!(
                    !rules.graph.tied && input_table.replace(t).is_none(),
                    "invalid mapped input table"
                );
                continue;
            }
            let index = if let Some(s) = t.name.strip_prefix("blk.") {
                s.split_once('.').context("layer key")?.0.parse::<usize>()?
            } else {
                spec.num_layers
            };
            by_layer[index].push(t);
        }
        let mut globals = loader.load(&mut gpu, &by_layer[spec.num_layers], plan.globals)?;
        let embedding = if let Some(t) = input_table {
            let live = guard(headroom)?;
            let (owner, m) =
                HostWeights::embedding(source, t, &live, headroom, loader.transfer.len())?;
            ensure!(
                globals
                    .matrices
                    .insert("token_embd".to_owned(), m)
                    .is_none()
            );
            loader.weights.mapped += t.stored_bytes;
            loader.payload.mapped += t.stored_bytes;
            Some(owner)
        } else {
            None
        };
        let layers = by_layer
            .iter()
            .zip(&plan.layers)
            .map(|(t, &tier)| loader.load(&mut gpu, t, tier))
            .collect::<Result<Vec<_>>>()?;
        let before_cache = gpu.bytes;
        let cache = match early {
            Some(cache) => cache,
            None => {
                let live = guard(headroom)?;
                loader.peaks.update(&live);
                let reserve = plan
                    .overhead
                    .gpu
                    .checked_sub(allocated as u64)
                    .context("invalid remaining cache size")?;
                ensure!(
                    reserve <= GpuPressure::live_room(&live, 0),
                    "local KV reserve exceeded"
                );
                make_cache(&mut gpu)?
            }
        };
        ensure!(
            (allocated + (gpu.bytes - before_cache)) as u64 == plan.overhead.gpu,
            "dense memory ownership mismatch"
        );
        let mut journal = Vec::new();
        let n = usize::try_from(plan.overhead.checkpoint)?;
        journal.try_reserve_exact(n)?;
        journal.resize(n, 0);
        ensure!(
            loader.weights == plan.weights
                && gpu.bytes as u64 + plan.draft_gpu == plan.gpu_required
                && plan.host_required
                    == loader.weights.mapped
                        + loader.weights.pageable
                        + loader.transfer.len() as u64
                        + journal.len() as u64
                        + plan.lookup_bytes
                        + ((ctx + spec.vocab_size) * 4) as u64,
            "dense allocation mismatch"
        );
        // The host reservation is reused, never two concurrent staging budgets.
        drop(loader.transfer);
        let uploads = if plan.weights.pageable > 0 {
            Some(std::cell::RefCell::new(
                super::super::gpu::WeightUploads::new()?,
            ))
        } else {
            None
        };
        loader.peaks.update(&guard(headroom)?);
        eprintln!(
            "Dense startup {}",
            json!({"quantized":true,"load_s":start.elapsed().as_secs_f64(),"ctx":ctx,
            "weights":loader.weights,"mapped_embeddings":plan.mapped_embeddings,"gpu_allocated":gpu.bytes,"draft_reserved":plan.draft_gpu,"host_reserved":plan.host_required,
            "overhead":plan.overhead,"peaks":loader.peaks,"audit":plan.audit["matches"]})
        );
        #[cfg(feature = "matrix-trial")]
        if trial && enabled("SPUD_BENCH_DECODE_SCAN") {
            eprintln!("Region order late_kv={late}");
            super::super::bandwidth::scan::regions(&gpu, work.gate)?;
        }
        Ok(Self {
            gpu,
            #[cfg(feature = "dflash-eval")]
            flash: None,
            graph: None,
            graph_enabled,
            repack,
            graph_steps: 0,
            weight_payload: loader.payload,
            uploads,
            _embedding: embedding,
            globals,
            layers,
            cache,
            work,
            ropes: rope_kinds(rules),
            spec: spec.clone(),
            position: 0,
            ctx,
            tile,
            checks: GuardClock::default(),
            headroom,
            journal,
            peaks: loader.peaks,
        })
    }
}
