use super::*;
#[derive(Default, Serialize)]
pub(super) struct Weights {
    #[serde(skip)]
    pub(super) shared: Option<spill::Shared>,
    #[serde(skip)]
    pub(super) wide_draft: bool,
    #[serde(skip)]
    pub(super) ngram: bool,
    pub(super) decoder: u64,
    pub(super) mapped_embedding: u64,
    pub(super) experts: u64,
    pub(super) ple_on_disk: u64,
    pub(super) inactive_mtp: u64,
    pub(super) active_mtp: u64,
    #[cfg(feature = "dflash-eval")]
    #[serde(skip)]
    pub(super) dflash: Option<u64>,
    pub(super) vision_on_disk: u64,
    #[serde(skip)]
    pub(super) prefix: Vec<u64>,
    #[serde(skip)]
    pub(super) largest_triple: u64,
    /// Some layer differs from the IQ4_XS gate/up and Q4_K down triple.
    #[serde(skip)]
    pub(super) mixed_experts: bool,
}

impl Weights {
    pub(super) fn price_embedding(&mut self, tensors: &[Tensor], mapped: bool) -> Result<()> {
        self.mapped_embedding = if mapped {
            tensors
                .iter()
                .find(|t| t.name == "token_embd.weight" && t.role == Role::Decoder)
                .context("missing input embedding")?
                .stored_bytes
        } else {
            0
        };
        Ok(())
    }

    pub(super) fn from_tensors(tensors: &[Tensor]) -> Result<Self> {
        let mut sizes = [0; 40];
        let mut weights = Self::default();
        for t in tensors {
            match t.role {
                Role::Decoder => {
                    weights.decoder = weights
                        .decoder
                        .checked_add(super::slab_stride(t.stored_bytes)?)
                        .context("decoder size overflow")?
                }
                Role::Mtp => weights.inactive_mtp += t.stored_bytes,
                Role::Vision => weights.vision_on_disk += t.stored_bytes,
                Role::Ple => weights.ple_on_disk = t.stored_bytes,
                Role::Expert => {
                    let layer: usize =
                        t.name.split('.').nth(1).context("missing layer")?.parse()?;
                    ensure!(
                        layer < 40 && t.stored_bytes % 256 == 0,
                        "invalid expert matrix"
                    );
                    let down = t.name.ends_with("ffn_down_exps.weight");
                    weights.mixed_experts |= t.encoding
                        != if down {
                            spud_format::layout::Encoding::Q4_K
                        } else {
                            spud_format::layout::Encoding::IQ4_XS
                        };
                    sizes[layer] += t.stored_bytes / 256;
                    weights.experts += t.stored_bytes;
                }
            }
        }
        // Whole gate/up/down triples. Distribute by expert ID across layers
        // before advancing to the next ID, without averaging mixed sizes.
        weights.largest_triple = sizes.into_iter().max().unwrap();
        weights.prefix.push(0);
        for (_, size) in memory::expert_order(&sizes, COUNT / sizes.len()) {
            weights.prefix.push(weights.prefix.last().unwrap() + size);
        }
        Ok(weights)
    }
}

/// Limit a startup reduction to the additional RAM available for whole
/// expert triples. XL layers have different sizes, so price the exact suffix.
#[cfg(feature = "hip")]
pub(crate) fn host_floor(tensors: &[Tensor], current: usize, spare: u64) -> Result<usize> {
    let weights = Weights::from_tensors(tensors)?;
    let minimum = weights.prefix[current].saturating_sub(spare);
    Ok(weights.prefix[..current].partition_point(|&size| size < minimum))
}

/// The largest placement up to `current` whose dropped triples free at least
/// `bytes` of VRAM, priced by the same exact suffix as `host_floor`.
#[cfg(feature = "hip")]
pub(crate) fn release(tensors: &[Tensor], current: usize, bytes: u64) -> Result<usize> {
    let weights = Weights::from_tensors(tensors)?;
    let target = weights.prefix[current].saturating_sub(bytes);
    Ok(memory::fit_prefix(&weights.prefix[..=current], target))
}

#[derive(Serialize)]
pub struct Reserve {
    pub prefill_tile: u64,
    pub kv_q8: u64,
    /// Pinned target KV suffix included in host_scratch and shared usage.
    pub basin_host: u64,
    pub kv_q4: u64,
    pub kv_nvfp4: u64,
    pub index: u64,
    pub recurrence: u64,
    pub convolution: u64,
    pub gpu_scratch: u64,
    /// Device staging ring inside gpu_scratch.
    pub expert_staging: u64,
    /// Pinned ring inside host_scratch. Direct DMA only stages route metadata.
    pub host_staging: u64,
    pub host_scratch: u64,
    /// Included in host_scratch when the pack includes a vision projector.
    pub vision_host: u64,
    pub ple_cache_and_staging: u64,
    pub mtp_weights: u64,
    pub mtp_cache: u64,
    pub verify_states: u64,
    #[cfg(feature = "dflash-eval")]
    pub dflash_gpu: u64,
}

#[derive(Serialize)]
pub struct Placement {
    pub weight_tiers: tiers::Bytes,
    pub expert_tiers: Vec<tiers::Experts>,
    pub shared_weight_limit: u64,
    pub shared_required: u64,
    pub shared_deficit: u64,
    pub spill_device: u64,
    pub spill_host: u64,
    #[serde(skip)]
    pub(super) layer_slots: Option<[usize; 40]>,
    #[cfg(feature = "matrix-trial")]
    #[serde(skip)]
    pub(crate) startup: Vec<super::hotset::Order>,
    #[cfg(feature = "matrix-trial")]
    #[serde(skip)]
    pub(crate) parallel_load: bool,
    pub mapped_embedding: u64,
    pub ngram: bool,
    pub ple_queue_depth: u32,
    #[serde(skip)]
    pub mirror_from: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub balance: Option<balance::Split>,
    pub kernels: Kernels,
    pub cpu_activations: CpuActivations,
    pub reserve: Reserve,
    pub gpu_experts: usize,
    pub cpu_experts: usize,
    pub gpu_expert_bytes: u64,
    pub gpu_required: u64,
    pub host_required: u64,
    pub gpu_deficit: u64,
    pub host_deficit: u64,
}
// Price-preserving redistribution: only exchange whole triples of identical
// byte cost. Keep each layer within 32 slots of its uniform assignment.
#[cfg(feature = "hip")]
pub(super) fn skew_slots(total: usize, costs: [u64; 40], counts: &[u32]) -> Result<[usize; 40]> {
    ensure!(counts.len() == COUNT && total <= COUNT);
    let uniform: [usize; 40] = std::array::from_fn(|i| total.saturating_sub(i).div_ceil(40));
    let mut slots = uniform;
    let mut sorted = counts.to_vec();
    for layer in sorted.as_chunks_mut::<256>().0 {
        layer.sort_unstable_by(|a, b| b.cmp(a));
    }
    for (idx, &price) in costs.iter().enumerate() {
        if costs[..idx].contains(&price) {
            continue;
        }
        let mut choices = Vec::new();
        let mut available = 0;
        for i in 0..40 {
            if costs[i] != price {
                continue;
            }
            let low = uniform[i]
                .saturating_sub(32)
                .max(usize::from(uniform[i] > 0));
            available += uniform[i] - low;
            slots[i] = low;
            for j in low..(uniform[i] + 32).min(256) {
                choices.push((
                    std::cmp::Reverse(sorted[i * 256 + j]),
                    j >= uniform[i],
                    j,
                    i,
                ));
            }
        }
        choices.sort_unstable();
        for (_, _, _, i) in choices.into_iter().take(available) {
            slots[i] += 1;
        }
    }
    ensure!(slots.iter().sum::<usize>() == total);
    Ok(slots)
}

impl Placement {
    pub fn layer_experts(&self, i: usize) -> usize {
        self.layer_slots
            .map_or_else(|| self.gpu_experts.saturating_sub(i).div_ceil(40), |s| s[i])
    }

    #[cfg(feature = "hip")]
    pub fn use_skew(&mut self, tensors: &[Tensor], counts: &[u32]) -> Result<()> {
        ensure!(
            self.mirror_from.is_none()
                && self.balance.is_none()
                && self.kernels.device_routing
                && !self.has_spill(),
            "skew requires device routing without balancing or a tuning mirror"
        );
        let weights = Weights::from_tensors(tensors)?;
        let costs = std::array::from_fn(|i| weights.prefix[i + 1] - weights.prefix[i]);
        let slots = skew_slots(self.gpu_experts, costs, counts)?;
        ensure!(
            slots
                .iter()
                .zip(costs)
                .map(|(s, b)| *s as u64 * b)
                .sum::<u64>()
                == self.gpu_expert_bytes,
            "expert allocation changed byte budget"
        );
        for (range, &n) in self.expert_tiers.iter_mut().zip(&slots) {
            range.vram_experts = n;
            range.mapped_experts = 256 - n;
        }
        self.layer_slots = Some(slots);
        Ok(())
    }

    pub(super) fn fits(&self) -> bool {
        self.gpu_deficit == 0 && self.host_deficit == 0 && self.shared_deficit == 0
    }
}
