//! Adapt shared logical counters to the reversible target placement.
use super::residency::history::Counts;
use anyhow::Result;
use spud_reference::Model;
use std::path::PathBuf;
#[cfg(feature = "matrix-trial")]
pub(super) mod resume;

pub(super) struct History {
    prompt: Counts,
    #[cfg(feature = "matrix-trial")]
    decoded: Option<(Counts, u32)>,
}

impl History {
    pub(super) fn for_serve(pack: &Model, options: &super::Options) -> Result<Option<Self>> {
        #[cfg(feature = "matrix-trial")]
        if options.implicit_preload {
            return Ok(Self::load_options(pack, options).unwrap_or_else(|err| {
                eprintln!("Expert preload unavailable: {err}");
                None
            }));
        }
        Self::load_options(pack, options)
    }

    fn load_options(pack: &Model, options: &super::Options) -> Result<Option<Self>> {
        if !options.expert_history && !options.clear_expert_history {
            return Ok(None);
        }
        let profile = Self::open(pack, options.clear_expert_history)?;
        #[cfg(feature = "matrix-trial")]
        let profile = if let Some(rows) = options.preload_decode_rows {
            let history = Counts::load(
                &Self::root()?.join("decode-v1"),
                pack.directory_digest,
                false,
                &pack.spec,
            )?;
            Self {
                decoded: Some((history, rows)),
                ..profile
            }
        } else {
            profile
        };
        Ok(options.expert_history.then_some(profile))
    }
    fn root() -> Result<PathBuf> {
        let root = std::env::var_os("LOCALAPPDATA")
            .ok_or_else(|| anyhow::anyhow!("expert history needs LOCALAPPDATA"))?;
        Ok(PathBuf::from(root).join("Spud/expert-history"))
    }
    pub(super) fn open(pack: &Model, clear: bool) -> Result<Self> {
        let model = pack.directory_digest;
        let root = Self::root()?;
        #[cfg(feature = "matrix-trial")]
        if clear {
            resume::Resume::clear(&model)?;
            Counts::load(&root.join("decode-v1"), model, true, &pack.spec)?;
        }
        Ok(Self {
            prompt: Counts::load(&root.join("v1"), model, clear, &pack.spec)?,
            #[cfg(feature = "matrix-trial")]
            decoded: None,
        })
    }

    pub(super) fn counts(&self) -> &[u32] {
        self.prompt.counts()
    }

    pub(super) fn record(&mut self, rows: &[Vec<u32>]) -> Result<()> {
        self.prompt.accumulate(rows, 128)
    }

    #[cfg(feature = "matrix-trial")]
    fn startup_counts(&self) -> &[u32] {
        if self.counts().iter().all(|&n| n == 0)
            && let Some((decode, _)) = &self.decoded
        {
            return decode.counts();
        }
        self.counts()
    }

    #[cfg(feature = "matrix-trial")]
    pub(super) fn preload(
        &self,
        plan: &mut crate::plan::Placement,
        options: &super::Options,
        pack: &Model,
        retry: bool,
    ) -> Result<()> {
        use crate::plan::hotset::Order;
        if !options.elastic_experts
            || !options.depth.two
            || !options.rolling_experts
            || !plan.kernels.device_routing
            || plan.kernels.cpu_short_tiles
            || plan.mirror_from.is_some()
            || plan.balance.is_some()
            || plan.has_spill()
            || plan.gpu_experts == 0
            || plan.cpu_experts == 0
        {
            eprintln!("Expert preload skipped: incompatible placement");
            return Ok(());
        }
        plan.parallel_load = options.preload_parallel;
        // A short interactive workload may have enough committed decode
        // rows but no 128-row prompt yet. Use either independent signal.
        let counts = self.startup_counts();
        if counts.iter().all(|&v| v == 0) {
            eprintln!("Expert preload skipped: empty history");
            return Ok(());
        }
        // Recompute against the current KV, scratch, expert costs and live
        // budget after every pressure retry. Never trust a saved slot count.
        // Equal total bytes can still move a slab across a WDDM boundary.
        // On retries keep the normal slab geometry, but retain hot IDs within
        // every tier. An explicit --skew-experts has already set the quotas.
        if !retry && !options.skew_experts {
            plan.use_skew(&pack.inventory.tensors, counts)?;
        }
        let mut before = 0u64;
        let mut after = 0u64;
        let mut changes = 0;
        for (i, hits) in counts.chunks_exact(self.prompt.width()).enumerate() {
            let first = plan.layer_experts(i);
            let order = Order::new(hits, first)?;
            changes += order.replacements();
            for (id, &count) in hits.iter().enumerate() {
                if id < first {
                    before += u64::from(count);
                }
                if (order.slots[id] as usize) < first {
                    after += u64::from(count);
                }
            }
            plan.startup.push(order);
        }
        eprintln!(
            "Expert preload {}",
            serde_json::json!({
                "changed": changes, "permanent": plan.gpu_experts, "retry": retry, "bytes": plan.gpu_expert_bytes,
                "historical_hits_before":before, "historical_hits_after":after,
                "historical_routes": counts.iter().map(|&n| u64::from(n)).sum::<u64>(),
                "capacities": (0..plan.startup.len()).map(|i| plan.layer_experts(i)).collect::<Vec<_>>()
            })
        );
        Ok(())
    }

    #[cfg(feature = "matrix-trial")]
    pub(super) fn nano_prior(&self) -> Vec<u32> {
        let scores = self
            .counts()
            .chunks_exact(self.prompt.width())
            .map(|layer| layer.iter().map(|n| n.saturating_mul(256)).collect())
            .collect();
        self.blend(scores).into_iter().flatten().collect()
    }

    #[cfg(feature = "matrix-trial")]
    pub(super) fn tracks_decode(&self) -> bool {
        self.decoded.is_some()
    }

    #[cfg(feature = "matrix-trial")]
    pub(super) fn record_decode(&mut self, rows: &[Vec<u32>]) {
        if let Some((decoded, _)) = &mut self.decoded
            && let Err(error) = decoded.accumulate(rows, 32)
        {
            eprintln!("Could not save decode history: {error}");
        }
    }

    #[cfg(feature = "matrix-trial")]
    pub(super) fn begin(&self, heat: &mut super::residency::Heat) {
        if let Some((decode, _)) = &self.decoded {
            let width = decode.width();
            heat.committed = Some(vec![vec![0; width]; decode.counts().len() / width]);
        }
    }

    #[cfg(feature = "matrix-trial")]
    pub(super) fn blend(&self, mut scores: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
        if let Some((decoded, cap)) = &self.decoded {
            decoded.blend(&mut scores, *cap);
        }
        scores
    }

    #[cfg(feature = "matrix-trial")]
    pub(super) fn finish(&mut self, heat: Option<&mut super::residency::Heat>) {
        if let Some(rows) = heat.and_then(|h| h.committed.take()) {
            self.record_decode(&rows);
        }
    }
}

#[cfg(all(test, feature = "matrix-trial"))]
mod tests;
