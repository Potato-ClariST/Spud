//! Geometry-based planning for new adapters. All budgets are usable bytes
//! after external reservations. Pageable and mapped consume the same host RAM.
use super::*;
use spud_format::{ExpertId, ModelSpec};
pub(crate) use tile::Tile;
pub(super) use tile::place_auto;
#[cfg(any(test, feature = "hip"))]
use tile::tile;
fn zero_bytes(bytes: &u64) -> bool {
    *bytes == 0
}
pub(crate) const DENSE_TILE: usize = 128;
pub(crate) const TRANSFER: u64 = 8 * MIB;
pub(super) const SHARED_MARGIN: u64 = 512 * MIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) enum LayerTier {
    Vram,
    Mapped,
    Pageable,
}
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct Experts {
    pub vram_experts: usize,
    pub mapped_experts: usize,
    pub pageable_experts: usize,
}
impl Experts {
    pub fn tier(self, id: ExpertId) -> Result<LayerTier> {
        let id = usize::from(id);
        ensure!(
            id < self.vram_experts + self.mapped_experts + self.pageable_experts,
            "invalid expert ID"
        );
        Ok(if id < self.vram_experts {
            LayerTier::Vram
        } else if id < self.vram_experts + self.mapped_experts {
            LayerTier::Mapped
        } else {
            LayerTier::Pageable
        })
    }
}
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub(crate) struct Bytes {
    pub vram: u64,
    pub mapped: u64,
    pub pageable: u64,
}
impl Bytes {
    pub fn total(self) -> Result<u64> {
        self.vram
            .checked_add(self.mapped)
            .and_then(|v| v.checked_add(self.pageable))
            .context("weight sum overflow")
    }
    pub(crate) fn add(&mut self, tier: LayerTier, n: u64) -> Result<()> {
        let v = match tier {
            LayerTier::Vram => &mut self.vram,
            LayerTier::Mapped => &mut self.mapped,
            LayerTier::Pageable => &mut self.pageable,
        };
        *v = v.checked_add(n).context("tier byte overflow")?;
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize)]
pub(super) struct Inventory {
    // Already included in globals and layers, respectively.
    pub embeddings: [u64; 2],
    pub globals: u64,
    pub layers: Vec<u64>,
    pub triples: Vec<u64>,
}
impl Inventory {
    pub fn from_source(pack: &dyn spud_reference::WeightSource) -> Result<Self> {
        let spec = pack.spec();
        let mut weights = Self {
            embeddings: [0; 2],
            globals: 0,
            layers: vec![0; spec.num_layers],
            triples: vec![0; spec.num_layers],
        };
        for t in &pack.inventory().tensors {
            if t.role == Role::Ple {
                continue;
            }
            let index = t
                .name
                .strip_prefix("blk.")
                .and_then(|s| s.split_once('.'))
                .map(|(n, _)| n.parse::<usize>())
                .transpose()?;
            let mut amount = if t.role == Role::Expert {
                t.stored_bytes
            } else {
                super::slab_stride(t.stored_bytes)?
            };
            if t.name == "token_embd.weight" {
                weights.embeddings[0] = amount;
            } else if spec.is_nemochonk() && t.name.ends_with(".nextn.token_embd.weight") {
                weights.embeddings[1] = amount;
            }
            let dst = if t.role == Role::Expert {
                let experts = spec.num_experts() as u64;
                ensure!(experts != 0 && amount.is_multiple_of(experts));
                amount /= experts;
                weights
                    .triples
                    .get_mut(index.context("missing expert layer")?)
                    .context("bad expert layer")?
            } else if let Some(i) = index.filter(|&i| i < spec.num_layers) {
                &mut weights.layers[i]
            } else {
                &mut weights.globals
            };
            *dst = dst.checked_add(amount).context("weight size overflow")?;
        }
        Ok(weights)
    }
}
#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Budget {
    pub gpu: u64,
    pub mapped: u64,
    pub host: u64,
}
#[derive(Debug, Serialize)]
pub(crate) struct ModelPlan {
    pub weights: Bytes,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cache_slots: Vec<usize>,
    pub mapped_embeddings: bool,
    pub mapped_shadows: bool,
    pub shadow_bytes: u64,
    #[serde(skip_serializing_if = "crate::plan::tiers::zero_bytes")]
    pub lookup_bytes: u64,
    #[serde(skip_serializing_if = "zero_bytes")]
    pub draft_gpu: u64,
    pub globals: LayerTier,
    pub layers: Vec<LayerTier>,
    pub experts: Vec<Experts>,
    pub overhead: capacity::ModelOverhead,
    #[serde(skip)]
    pub(crate) audit: Value,
    pub gpu_required: u64,
    pub host_required: u64,
}
#[cfg(any(test, feature = "hip"))]
impl ModelPlan {
    pub fn vram_experts(&self) -> usize {
        self.experts.iter().map(|e| e.vram_experts).sum()
    }
}
#[cfg(any(test, feature = "hip"))]
pub(super) fn place(
    spec: &ModelSpec,
    inventory: &Inventory,
    ctx: u64,
    limits: Budget,
    cpu: bool,
) -> Result<ModelPlan> {
    place_with_tile(spec, inventory, ctx, limits, cpu, tile(None, ctx))
}
#[cfg(any(test, feature = "hip"))]
pub(super) fn place_with_tile(
    spec: &ModelSpec,
    inventory: &Inventory,
    ctx: u64,
    limits: Budget,
    cpu: bool,
    tile: impl Into<Tile>,
) -> Result<ModelPlan> {
    let percent = cache_percent(spec, cpu)?;
    place_with_cache(spec, inventory, ctx, limits, cpu, tile, percent)
}
const AUTO_CACHE: usize = usize::MAX;
/// The share of VRAM experts with a remappable slot, from the environment.
pub(super) fn cache_percent(spec: &ModelSpec, cpu: bool) -> Result<usize> {
    if !spec.is_nemochonk() || cpu {
        return Ok(0);
    }
    match std::env::var("SPUD_NC_CACHE_PERCENT") {
        Ok(raw) => {
            let n = raw.parse::<usize>()?;
            ensure!(n <= 100, "invalid NemoChonk cache percentage");
            Ok(n)
        }
        Err(std::env::VarError::NotPresent) => Ok(AUTO_CACHE),
        Err(e) => Err(e.into()),
    }
}
/// `percent` of the NemoChonk experts in VRAM get a remappable slot.
pub(super) fn place_with_cache(
    spec: &ModelSpec,
    inventory: &Inventory,
    ctx: u64,
    limits: Budget,
    cpu: bool,
    tile: impl Into<Tile>,
    percent: usize,
) -> Result<ModelPlan> {
    let tile = tile.into();
    spec.validate()?;
    let count = spec.num_experts();
    ensure!(
        inventory.layers.len() == spec.num_layers && inventory.triples.len() == spec.num_layers
    );
    let mut overhead = if spec.is_nemochonk() && !cpu {
        super::nemochonk::overhead(spec, inventory, ctx, tile)?
    } else {
        capacity::model_overhead(spec, ctx, cpu, tile)?
    };
    let nano = spec.is_nemochonk() && !cpu;
    let embed = inventory.embeddings[0]
        .checked_add(inventory.embeddings[1])
        .context("embedding size overflow")?;
    let total = inventory
        .layers
        .iter()
        .try_fold(inventory.globals, |a, b| a.checked_add(*b))
        .and_then(|trunk| {
            inventory.triples.iter().try_fold(trunk, |sum, bytes| {
                sum.checked_add(bytes.checked_mul(count as u64)?)
            })
        })
        .context("weight size overflow")?;
    let excess = total.saturating_sub(limits.gpu.saturating_sub(overhead.gpu));
    // An untied input table needs one row per token. Map it before
    // staging an entire layer. A tied table also scores every output ID.
    let dense = !cpu && spec.dense_rules.as_ref().is_some_and(|r| !r.graph.tied);
    let mapped_embeddings = (nano || dense && excess > 0)
        && embed > 0
        && embed.is_multiple_of(4)
        && embed <= limits.mapped
        && embed <= limits.host.saturating_sub(overhead.host)
        && excess <= limits.mapped.saturating_sub(8 * MIB);
    let [base, draft] = if mapped_embeddings {
        inventory.embeddings
    } else {
        [0, 0]
    };
    if spec.dense_rules.is_some() && !cpu {
        if excess > base {
            overhead.staging = *inventory.layers.iter().max().context("missing layers")?;
            overhead.gpu = overhead
                .gpu
                .checked_add(overhead.staging)
                .context("staging overflow")?;
        }
        ensure!(
            overhead
                .gpu
                .checked_add(inventory.globals - base)
                .is_some_and(|n| n <= limits.gpu),
            "insufficient VRAM for global tensors and whole-layer staging"
        );
    }
    if nano {
        super::nemochonk::require_dense(
            inventory,
            overhead.gpu,
            limits.gpu.saturating_add(base + draft),
        )?;
    }
    let mut budget = limits.reserve(overhead.gpu, overhead.host)?;
    let mut weights = Bytes::default();
    if mapped_embeddings {
        budget.charge(LayerTier::Mapped, embed)?;
        weights.add(LayerTier::Mapped, embed)?;
    }
    let mut allocate = |bytes: u64| -> Result<LayerTier> {
        let tier = budget.place(bytes, cpu)?;
        weights.add(tier, bytes)?;
        Ok(tier)
    };
    let globals = allocate(inventory.globals - base)?;
    let layers = inventory
        .layers
        .iter()
        .enumerate()
        .map(|(i, &bytes)| allocate(bytes - if i + 1 == spec.num_layers { draft } else { 0 }))
        .collect::<Result<Vec<_>>>()?;
    let experts = balance::distribute(spec, &inventory.triples, &mut allocate)?;
    ensure!(count == 0 || experts.len() == spec.num_layers);
    let mut cache_slots = Vec::new();
    let mut shadow_bytes = 0;
    if spec.is_nemochonk() && !cpu {
        // A cache without explicit user sizing may use only spare mapped
        // capacity. Keep the existing pageable fallback for explicit requests.
        let percent = if percent == AUTO_CACHE {
            if mapped_embeddings && weights.pageable == 0 {
                let room = budget.room(LayerTier::Mapped).saturating_sub(
                    (experts.len() as u64) * super::nemochonk::cache_metadata(count, 1),
                );
                let full = experts
                    .iter()
                    .zip(&inventory.triples)
                    .map(|(e, &b)| e.vram_experts as u64 * b)
                    .sum::<u64>();
                (room.saturating_mul(100) / full.max(1)).min(100) as usize
            } else {
                0
            }
        } else {
            percent
        };
        ensure!(percent <= 100, "invalid NemoChonk cache percentage");
        for (e, &bytes) in experts.iter().zip(&inventory.triples) {
            let slots = e.vram_experts * percent / 100;
            cache_slots.push(slots);
            if slots > 0 || (e.pageable_experts == 0 && e.mapped_experts > 0 && tile.rows > 5) {
                shadow_bytes += bytes * slots as u64;
                let extra =
                    bytes * slots as u64 + super::nemochonk::cache_metadata(count, slots.max(1));
                budget
                    .charge(LayerTier::Pageable, extra)
                    .context("insufficient cache backing RAM")?;
                overhead.host += extra;
            }
        }
    }
    let mapped_shadows = shadow_bytes > 0 && shadow_bytes <= budget.mapped;
    let mut plan = ModelPlan {
        mapped_embeddings,
        mapped_shadows,
        shadow_bytes,
        lookup_bytes: 0,
        draft_gpu: 0,
        cache_slots,
        audit: Value::Null,
        weights,
        globals,
        layers,
        experts,
        overhead,
        gpu_required: limits.gpu - budget.gpu,
        host_required: limits.host - budget.host,
    };
    plan.audit = shadow::audit_model(spec, inventory, &plan, limits)?;
    Ok(plan)
}
#[cfg(feature = "hip")]
pub(crate) fn reference_plan(
    pack: &dyn spud_reference::WeightSource,
    limits: &Limits,
) -> Result<()> {
    place(
        pack.spec(),
        &Inventory::from_source(pack)?,
        limits.ctx,
        cpu_budget(limits)?,
        true,
    )?;
    Ok(())
}
#[cfg(windows)]
fn cpu_budget(limits: &Limits) -> Result<Budget> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: mem is a writable full-length MEMORYSTATUSEX.
    if unsafe { GlobalMemoryStatusEx(&mut mem) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(Budget {
        gpu: 0,
        mapped: 0,
        host: limits.host_available(mem.ullAvailPhys, 0)?,
    })
}
#[cfg(not(windows))]
fn cpu_budget(_: &Limits) -> Result<Budget> {
    bail!("supply simulated CPU host and GPU limits on this platform")
}
pub(crate) fn check_dense(source: &dyn spud_reference::WeightSource) -> Result<()> {
    let spec = source.spec();
    ensure!(spec.dense_rules.is_some(), "missing dense rules");
    spud_format::Inventory::validate_tensors(spec, &source.inventory().tensors)?;
    for t in &source.inventory().tensors {
        spud_format::capabilities::dense_kind(&t.into())?;
    }
    Ok(())
}

pub(crate) fn check_nemochonk(source: &dyn spud_reference::WeightSource) -> Result<()> {
    let spec = source.spec();
    ensure!(spec.is_nemochonk(), "missing nemochonk rules");
    spud_format::Inventory::validate_tensors(spec, &source.inventory().tensors)?;
    for t in &source.inventory().tensors {
        spud_format::capabilities::nemochonk_kind(&t.into())?;
    }
    Ok(())
}

#[cfg(feature = "hip")]
pub(crate) fn dense_plan(
    source: &dyn spud_reference::WeightSource,
    ctx: usize,
    limits: Option<&Limits>,
    pageable_only: bool,
) -> Result<ModelPlan> {
    check_dense(source)?;
    let (readings, total, free, ram) = live()?;
    let mut budget = Budget {
        gpu: gpu_cap(total, limits.and_then(|l| l.gpu_mib))?.min(free),
        host: if let Some(l) = limits {
            l.host_available(ram, 0)?
        } else {
            ram.saturating_sub(DEFAULT_HOST_HEADROOM_MIB * MIB)
        },
        mapped: 0,
    };
    if !pageable_only && readings["mapped_host"] == true {
        budget.mapped = shared_limit(
            &readings,
            budget.host,
            limits.and_then(|l| l.mapped_mib),
            None,
        )?;
    }
    let inventory = Inventory::from_source(source)?;
    if let Some(l) = limits.filter(|l| l.ctx == ctx as u64) {
        return Ok(place_auto(source.spec(), &inventory, l, budget, false, 0)?.0);
    }
    let tile = tile(limits, ctx as u64);
    place_with_tile(source.spec(), &inventory, ctx as u64, budget, false, tile)
}

mod report;
pub(super) use report::report;

#[cfg(test)]
mod tests;
