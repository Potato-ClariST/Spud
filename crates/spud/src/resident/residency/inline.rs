//! Keep a short prompt's staged experts for decode and reuse intact replicas.
use super::*;
use crate::resident::weights::quant::ExpertLayout;
use std::collections::BTreeMap;

// Staging and lending must pack exactly the same size classes from the
// high end of each allocation. Only the ordinary target KV and index tails
// stay idle during ordinary prefill with an optional short trailing tile.
pub(super) struct Layout {
    pub widths: Vec<usize>,
    pub bytes: usize,
    pub mixed: bool,
    pattern: Vec<usize>,
}

impl Layout {
    pub fn new(rt: &Runtime) -> Result<Self> {
        let widths = rt
            .weights
            .layers
            .iter()
            .map(|l| {
                let w = l.decode.context("missing device router")?;
                Ok(w.layout.strides().iter().sum::<usize>())
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = *widths.iter().max().context("missing expert layers")?;
        let mixed = rt.rolling_experts && widths.iter().any(|&w| w != bytes);
        let pattern = if mixed {
            slot_pattern(&widths)
        } else {
            vec![bytes]
        };
        ensure!(pattern.iter().all(|w| *w > 0 && w.is_multiple_of(4096)));
        Ok(Self {
            widths,
            bytes,
            mixed,
            pattern,
        })
    }

    pub fn slots(&self, s: Span, keep: usize) -> impl Iterator<Item = Span> + '_ {
        let end = crate::plan::workspace::aligned_end(u64::from(s) as usize, s.size());
        packed_offsets(end, keep, &self.pattern).map(move |(offset, len)| s.part(offset, len))
    }

    pub fn target(&self, rt: &Runtime, protect: usize) -> (Vec<Span>, usize) {
        let mut slots = Vec::new();
        for &kv in rt.cache.kv.iter().filter(|_| rt.cache.basin.is_none()) {
            slots.extend(self.slots(kv, protect * rt.cache.values.row_bytes()));
        }
        let kv = slots.len();
        let stride = rt.cache.ctx / 4 * 512;
        for i in 0..rt.cache.kv.len() {
            let index = rt.cache.blocks().part(i * stride, stride);
            slots.extend(self.slots(index, protect.div_ceil(4) * 512));
        }
        (slots, kv)
    }
}

pub(in crate::resident) struct InlineCopies {
    free: BTreeMap<usize, Vec<Span>>,
    prior: std::collections::HashMap<usize, Span>,
    logical: [usize; EXPERTS],
    pub(in crate::resident) ready: CacheSlots,
}

impl InlineCopies {
    pub(in crate::resident) fn new(
        rt: &Runtime,
        n: usize,
        previous: &CacheSlots,
    ) -> Result<Option<Box<Self>>> {
        if !rt.rolling_experts
            || rt.balance.is_some()
            || rt.loan.is_some()
            || rt.gpu.spill.is_some()
            || rt.route_counts.is_none()
            || rt.stream.is_none()
            || n > rt.tile + 128
            || rt.prompt_work.is_some()
        {
            return Ok(None);
        }
        // At least the maximum rolling horizon, even for a shorter reply.
        // The actual loan will match by logical ID and exact address.
        let protect = n.saturating_add(HORIZON).min(rt.cache.ctx);
        let layout = Layout::new(rt)?;
        let (slots, _) = layout.target(rt, protect);
        // A prior loan's address map outlives its physical permutation.
        // Read only replicas that still fit in the protected suffix.
        // Never overwrite any of them while consulting this map.
        let plan = Self::from_slots(slots, previous, &layout.widths);
        Ok(Some(Box::new(plan)))
    }

    pub(in crate::resident) fn from_slots(
        slots: Vec<Span>,
        previous: &CacheSlots,
        widths: &[usize],
    ) -> Self {
        let mut free = BTreeMap::<_, Vec<_>>::new();
        let mut prior = std::collections::HashMap::new();
        for slot in slots.into_iter().rev() {
            if previous.is_empty() {
                free.entry(slot.size()).or_default().push(slot);
            } else if let Some(&key) = previous.get(&u64::from(slot))
                && let Some(&width) = widths.get(key / EXPERTS)
                && width <= slot.size()
            {
                prior.insert(key, slot.part(0, width));
            }
        }
        Self {
            free,
            prior,
            logical: [N; EXPERTS],
            ready: CacheSlots::new(),
        }
    }

    pub(in crate::resident) fn source(&self, physical: usize) -> Option<Span> {
        self.prior.get(self.logical.get(physical)?).copied()
    }

    // Physical IDs are authoritative only after the reversible swaps.
    pub(in crate::resident) fn bind(
        &mut self,
        layer: usize,
        map: Option<&[spud_format::ExpertId]>,
    ) -> Result<()> {
        ensure!(layer < LAYERS && map.is_none_or(|s| s.len() == EXPERTS));
        self.logical.fill(N);
        for id in 0..EXPERTS {
            let physical = map.map_or(id, |s| usize::from(s[id]));
            ensure!(physical < EXPERTS && self.logical[physical] == N);
            self.logical[physical] = layer * EXPERTS + id;
        }
        Ok(())
    }

    // Called before the ring slot's completion event. Every run in routes
    // has exactly one gate/up/down triple, in the order used by prepare().
    pub(in crate::resident) fn keep(
        &mut self,
        routes: &[u32],
        layout: ExpertLayout,
        w: [Span; 3],
    ) -> Result<()> {
        let strides = layout.strides();
        let Some(slots) = self.free.get_mut(&strides.iter().sum::<usize>()) else {
            return Ok(());
        };
        for (row, group) in routes.chunk_by(|a, b| a & 255 == b & 255).enumerate() {
            let Some(dst) = slots.pop() else { break };
            let key = self.logical[(group[0] & 255) as usize];
            ensure!(key < N);
            let mut offset = 0;
            for (src, bytes) in w.into_iter().zip(strides) {
                dst.part(offset, bytes)
                    .copy_from(src.part(row * bytes, bytes))?;
                offset += bytes;
            }
            ensure!(self.ready.insert(dst.into(), key).is_none());
        }
        Ok(())
    }
}
