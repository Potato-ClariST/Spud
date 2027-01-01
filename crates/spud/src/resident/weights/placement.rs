//! Manage expert slots, promotion and rollback at prompt boundaries.
use super::*;

pub(super) use crate::resident::residency::promotions;

// A turn can leave any permutation of the two tiers. Factor its inverse
// into two rounds of disjoint physical swaps. On a cycle where the logical
// map advances k to k+1, the reflections k -> -k and k -> -k-1 compose
// to k -> k-1. Restoring a single exchange uses just one swap.
fn restore_rounds(slots: &[spud_format::ExpertId]) -> [Vec<(usize, usize)>; 2] {
    let mut rounds = [Vec::new(), Vec::new()];
    let mut seen = vec![false; slots.len()];
    let mut cycle = Vec::new();
    for start in 0..slots.len() {
        if seen[start] {
            continue;
        }
        cycle.clear();
        let mut i = start;
        while !seen[i] {
            seen[i] = true;
            cycle.push(i);
            i = slots[i] as usize;
        }
        debug_assert_eq!(i, start);
        for (offset, pairs) in rounds.iter_mut().enumerate() {
            let n = cycle.len();
            for k in 0..n {
                let j = (n - k - offset) % n;
                if k < j {
                    let (a, b) = (cycle[k], cycle[j]);
                    pairs.push((a.min(b), a.max(b)));
                }
            }
        }
    }
    rounds
}

impl Layer {
    // Copyright 2026 Deadcode and the radiance contributors.
    // Radiance a0958bd6 core/place/mover.h (Apache-2.0). Fixed-stride
    // expert slots across two tiers. Spud swaps only at a drained prompt
    // boundary, so there is no concurrent mover or shadow allocation.
    pub fn prepare_decode(&mut self, slots: Span) -> Result<()> {
        let [gate, up, down] = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .map(|name| &self.host[name]);
        let first = gate.first;
        let vram = self
            .quant_weights()
            .context("unsupported routed expert layout")?;
        let shared_matrices = [
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ]
        .map(|name| &self.device[name]);
        let shared = shared_matrices.map(|m| m.data);
        let shared_types = shared_matrices.map(|m| m.enc);
        ensure!(
            first <= 256
                && self.f32_router().is_some()
                && self.get("ffn_gate_inp_shexp.weight").size() == 2048 * 4,
            "invalid device router"
        );
        let mut mapped = vram;
        for (i, m) in [gate, up, down].into_iter().enumerate() {
            let stride = quant::expert_bytes(m.encoding);
            ensure!(
                shared[i].size() == quant::expert_bytes(shared_types[i])
                    && m.first == first
                    && m.host_bytes() == (256 - first) * stride
                    && vram[i].size() == first * stride,
                "invalid device expert slabs"
            );
            if first != 256 {
                mapped[i] = if let Some(span) = m.data.device() {
                    span
                } else if m.overflow.is_some() && m.data.is_empty() {
                    vram[i].part(0, 0)
                } else {
                    anyhow::bail!("missing mapped expert slab")
                };
            }
        }
        self.decode = Some(quant::DeviceExperts {
            layout: self.expert_layout()?,
            tables: None,
            window_cache: None,
            shared,
            shared_types,
            vram,
            mapped,
            first,
            slots,
        });
        self.publish_slots()
    }

    pub(in crate::resident) fn tune_split(&mut self, full: [Span; 3], first: usize) -> Result<()> {
        ensure!(
            self.slots.is_none(),
            "restore promoted experts before tuning"
        );
        let slots = self.decode.context("device routing required")?.slots;
        for (name, allocation) in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .into_iter()
        .zip(full)
        {
            let m = self.device.get_mut(name).context("missing routed matrix")?;
            let cpu = self.host.get_mut(name).context("missing host matrix")?;
            ensure!(first <= 256 && m.stride * first <= allocation.size());
            ensure!(
                cpu.overflow.is_none(),
                "cannot change the split of a pageable expert suffix"
            );
            cpu.data.suffix((256 - first) * m.stride)?;
            m.data = allocation.part(0, first * m.stride);
            cpu.first = first;
        }
        self.prepare_decode(slots)
    }

    pub(super) fn publish_slots(&self) -> Result<()> {
        if let Some(w) = self.decode {
            let identity: [u8; 256] = std::array::from_fn(|i| i as u8);
            let bytes = match &self.slots {
                None => identity,
                Some(map) => crate::resident::weights::compact_map(map)?,
            };
            w.slots.upload(&bytes)?;
        }
        Ok(())
    }

    pub fn f32_router(&self) -> Option<Span> {
        let m = &self.device["ffn_gate_inp.weight"];
        (m.enc == F32 && m.cols == 2048 && m.rows == 256).then_some(m.data)
    }

    // CPU and GPU use identical native blocks for these three matrices.
    // Use the mapped slabs directly, or stage pageable slabs in the idle exchange.
    // A failed transfer invalidates this runtime. The caller must exit.
    pub(super) fn promote(
        &mut self,
        gpu: &Gpu,
        counts: &[u32],
        staging: &mut [u8],
    ) -> Result<usize> {
        ensure!(
            self.slots.is_none() && counts.len() == 256 && self.quant_weights().is_some(),
            "promotion needs unmodified UD expert slabs"
        );
        let first = self.host["ffn_gate_exps.weight"].first;
        self.place(gpu, counts, first, staging)
    }

    // Called at a drained boundary. A transfer failure retires the worker.
    pub(in crate::resident) fn place_reversible(
        &mut self,
        gpu: &Gpu,
        counts: &[u32],
        staging: &mut [u8],
    ) -> Result<(usize, usize)> {
        self.place_for_decode(gpu, counts, staging, None)
    }

    pub(in crate::resident) fn place_for_decode(
        &mut self,
        gpu: &Gpu,
        counts: &[u32],
        staging: &mut [u8],
        _remaining: Option<usize>,
    ) -> Result<(usize, usize)> {
        ensure!(
            self.decode.is_some() && counts.len() == 256 && self.quant_weights().is_some(),
            "reusable placement needs device routing"
        );
        let first = self.host["ffn_gate_exps.weight"].first;
        let prior = self.slots.as_deref();
        let mut next = prior.map_or_else(
            || (0..=255).collect::<Vec<spud_format::ExpertId>>(),
            |p| p.to_vec(),
        );
        let swaps = {
            #[cfg(feature = "matrix-trial")]
            if let Some(remaining) = _remaining {
                delta::transfer_delta(&mut next, counts, first, remaining, 8)
            } else {
                placement_delta(&mut next, counts, first)
            }
            #[cfg(not(feature = "matrix-trial"))]
            placement_delta(&mut next, counts, first)
        };
        // Count promoted experts retained in VRAM even if their original
        // exchange partner changed. The physical slot map is authoritative.
        let retained = prior.map_or(0, |old| {
            (first..next.len())
                .filter(|&id| (old[id] as usize) < first && (next[id] as usize) < first)
                .count()
        });
        let moved = self.apply_placement(gpu, first, next, swaps, staging)?;
        Ok((moved, retained))
    }

    pub(in crate::resident) fn retarget(
        &mut self,
        gpu: &Gpu,
        counts: &[u32],
        staging: &mut [u8],
    ) -> Result<usize> {
        ensure!(counts.len() == 256 && self.quant_weights().is_some());
        let first = self.host["ffn_gate_exps.weight"].first;
        self.place(gpu, counts, first, staging)
    }

    fn place(
        &mut self,
        gpu: &Gpu,
        counts: &[u32],
        first: usize,
        staging: &mut [u8],
    ) -> Result<usize> {
        let mut next = self.slots.clone().unwrap_or_else(|| (0..=255).collect());
        let swaps = placement_delta(&mut next, counts, first);
        self.apply_placement(gpu, first, next, swaps, staging)
    }

    // Revisit only cold residents after the original prompt has aged out.
    // The new pairs are expressed in physical slot order, even after a
    // previous retarget created cycles in the logical-to-physical map.
    pub(in crate::resident) fn replace_idle(
        &mut self,
        gpu: &Gpu,
        counts: &[u32],
        staging: &mut [u8],
    ) -> Result<usize> {
        let first = self.host["ffn_gate_exps.weight"].first;
        ensure!(counts.len() == 256 && self.quant_weights().is_some());
        let mut next = self.slots.clone().unwrap_or_else(|| (0..=255).collect());
        let swaps = idle_delta(&mut next, counts, first);
        self.apply_placement(gpu, first, next, swaps, staging)
    }

    fn apply_placement(
        &mut self,
        gpu: &Gpu,
        first: usize,
        next: Vec<spud_format::ExpertId>,
        swaps: Vec<(usize, usize)>,
        staging: &mut [u8],
    ) -> Result<usize> {
        let moved = swaps.len();
        if moved != 0 {
            self.swap_experts(gpu, first, &swaps, staging)?;
            // Unrouted layers use pageable staging and lack a GPU swap table.
            // Device-routed layers need only the current permutation.
            if self.decode.is_none() {
                self.swaps.push(swaps);
            }
            self.slots = Some(next);
            self.publish_slots()?;
        }
        Ok(moved)
    }

    pub(super) fn swap_experts(
        &mut self,
        gpu: &Gpu,
        first: usize,
        swaps: &[(usize, usize)],
        staging: &mut [u8],
    ) -> Result<()> {
        ensure!(
            self.host.values().all(|m| m.overflow.is_none()),
            "cannot swap staged experts"
        );
        // The drained permanent router map holds exactly enough space for
        // 128 pairs. publish_slots replaces it before any subsequent route.
        let pairs = if let Some(w) = self
            .decode
            .filter(|_| self.host["ffn_gate_exps.weight"].data.device().is_some())
        {
            ensure!(!swaps.is_empty() && swaps.len() <= 128);
            let mut bytes = [0u8; 256];
            for (&(a, b), pair) in swaps.iter().zip(bytes.as_chunks_mut::<2>().0) {
                ensure!(a < first && (first..256).contains(&b));
                *pair = [u8::try_from(a)?, u8::try_from(b - first)?];
            }
            w.slots.upload(&bytes)?;
            Some(w.slots)
        } else {
            None
        };
        for name in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let m = &self.device[name];
            let cpu = self.host.get_mut(name).unwrap();
            let stride = m.stride;
            ensure!(
                matches!(
                    m.blocks,
                    Some(BlockKernel::Routed(_) | BlockKernel::ExpertQuant)
                ) && cpu.first == first
                    && cpu.encoding == m.enc
                    && m.data.size() == first * stride
                    && cpu.data.len() == (256 - first) * stride
                    && (pairs.is_some() || staging.len() >= stride),
                "incompatible expert slabs"
            );
            if let Some(pairs) = pairs {
                let mapped = cpu.data.device().context("unmapped expert slab")?;
                ensure!(
                    stride.is_multiple_of(16)
                        && u64::from(mapped).is_multiple_of(16)
                        && u64::from(m.data).is_multiple_of(16)
                );
                gpu.grid(
                    c"swap_mapped",
                    "swap_mapped",
                    [stride.div_ceil(4096), swaps.len()],
                    256,
                    &mut [
                        m.data.into(),
                        mapped.into(),
                        pairs.into(),
                        u32::try_from(stride / 16)?.into(),
                    ],
                )?;
                continue;
            }
            let chunk = staging.len() / stride;
            for start in (0..first).step_by(chunk) {
                let end = first.min(start + chunk);
                let mut batch = swaps
                    .iter()
                    .filter(|&&(a, _)| (start..end).contains(&a))
                    .peekable();
                if batch.peek().is_none() {
                    continue;
                }
                let tmp = &mut staging[..(end - start) * stride];
                let device = m.data.part(start * stride, tmp.len());
                device.read(tmp)?;
                for &(a, b) in batch {
                    let i = (a - start) * stride;
                    let j = (b - first) * stride;
                    tmp[i..i + stride].swap_with_slice(&mut cpu.data[j..j + stride]);
                }
                device.upload(tmp)?;
            }
        }
        if pairs.is_some() {
            gpu.sync()?;
        }
        Ok(())
    }

    fn restore_device_order(
        &mut self,
        gpu: &Gpu,
        first: usize,
        pairs: &[(usize, usize)],
        staging: &mut [u8],
    ) -> Result<()> {
        let (cross, local): (Vec<_>, Vec<_>) = pairs
            .iter()
            .copied()
            .partition(|&(a, b)| a < first && b >= first);
        if !cross.is_empty() {
            self.swap_experts(gpu, first, &cross, staging)?;
        }
        if local.is_empty() {
            return Ok(());
        }
        let (device, host): (Vec<_>, Vec<_>) = local.into_iter().partition(|&(_, b)| b < first);
        let table = self.decode.context("missing router map")?.slots;
        if !device.is_empty() {
            let mut bytes = [0u8; 256];
            for (&(a, b), pair) in device.iter().zip(bytes.as_chunks_mut::<2>().0) {
                *pair = [u8::try_from(a)?, u8::try_from(b)?];
            }
            table.upload(&bytes)?;
        }
        for name in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let m = &self.device[name];
            let stride = m.stride;
            if !device.is_empty() {
                // The existing vector swap accepts two disjoint ranges of
                // the same allocation. No temporary expert slab is needed.
                ensure!(stride.is_multiple_of(16) && m.data.size() == first * stride);
                gpu.grid(
                    c"swap_mapped",
                    "swap_mapped",
                    [stride.div_ceil(4096), device.len()],
                    256,
                    &mut [
                        m.data.into(),
                        m.data.into(),
                        table.into(),
                        u32::try_from(stride / 16)?.into(),
                    ],
                )?;
            }
            let cpu = self.host.get_mut(name).unwrap();
            for &(a, b) in &host {
                let (left, right) = cpu.data.split_at_mut((b - first) * stride);
                left[(a - first) * stride..][..stride].swap_with_slice(&mut right[..stride]);
            }
        }
        if !device.is_empty() {
            gpu.sync()?;
        }
        Ok(())
    }

    pub(in crate::resident) fn undo_promotions(
        &mut self,
        gpu: &Gpu,
        staging: &mut [u8],
    ) -> Result<()> {
        if self.slots.is_some() {
            let first = self.host["ffn_gate_exps.weight"].first;
            if self.decode.is_some() {
                for pairs in restore_rounds(self.slots.as_deref().unwrap()) {
                    self.restore_device_order(gpu, first, &pairs, staging)?;
                }
            } else {
                while let Some(swaps) = self.swaps.pop() {
                    self.swap_experts(gpu, first, &swaps, staging)?;
                }
            }
            self.slots = None;
            self.publish_slots()?;
        }
        Ok(())
    }
}

mod delta;
use delta::{idle_delta, placement_delta};
#[cfg(test)]
mod tests;
