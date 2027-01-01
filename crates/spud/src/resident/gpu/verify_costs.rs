//! Optional compute-stream diagnostics. A single readback fences each prompt
//! tile or sampled target window. No per-kernel stream synchronization.
use super::{Handle, check, null_mut};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, ffi::CStr};

unsafe extern "C" {
    fn spud_wall_clock_khz(khz: *mut i32) -> i32;
}

// Markers use the same stream as the measured dispatch, bypassing grid_on
// to avoid recursion. The GPU allocation belongs to the worker.
pub(super) fn stamp(func: Handle, mut addr: u64, stream: Handle) -> Result<()> {
    let mut params = [std::ptr::from_mut(&mut addr).cast()];
    check(unsafe {
        super::hipModuleLaunchKernel(
            func,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            stream,
            params.as_mut_ptr(),
            null_mut(),
        )
    })
}

#[derive(Default, Serialize)]
struct Time {
    calls: u64,
    gpu_us: f64,
}
impl Time {
    fn add(&mut self, us: f64) {
        self.calls += 1;
        self.gpu_us += us;
    }
}

#[derive(Default, Serialize)]
struct Totals {
    windows: u64,
    rows: u64,
    sampled_windows: u64,
    invalid_times: u64,
    marker_us: f64,
    skipped_launches: u64,
    logical_bytes: u64,
    grouped_bytes: u64,
    // Ideal one-window cache. Only mapped logical IDs at the same layer
    // count, once each. These bytes are a reuse bound, not avoided reads.
    previous_mapped_bytes: u64,
    repeated_mapped_bytes: u64,
    expert_routes: u64,
    expert_groups: u64,
    mapped_routes: u64,
    mapped_groups: u64,
    // Per layer, bin i counts verified rows with i mapped top-eight ranks.
    mapped_by_layer: Vec<[u64; 9]>,
    // Bin i counts experts used by i+1 tokens. A pass may span two tiles.
    expert_runs: [u64; crate::resident::VERIFY_TILE],
    mapped_runs: [u64; crate::resident::VERIFY_TILE],
    pass_runs: [u64; 8],
    kernels: BTreeMap<&'static str, Time>,
    // Sampled expert projections grouped by the number of mapped triples
    // in the corresponding layer. These are subsets of kernels.
    projections: BTreeMap<&'static str, BTreeMap<usize, Time>>,
}

pub(in crate::resident) struct VerifyCosts {
    step: u32,
    sample: bool,
    totals: Totals,
    func: Handle,
    buffer: super::Span,
    khz: i32,
    names: Vec<&'static str>,
    groups: Vec<usize>,
    previous: Vec<[u64; 4]>,
}

impl VerifyCosts {
    // Bracket the compute stream's dependency on the copy stream. This
    // measures exposed wait, including event overhead, not total DMA time.
    pub(in crate::resident) fn start_wait(&mut self) -> Result<Option<u64>> {
        if !self.sample {
            return Ok(None);
        }
        Ok(self
            .start(c"staging.wait_ready", null_mut())?
            .map(|(_, addr)| addr))
    }
    pub(in crate::resident) fn end_wait(&self, addr: u64) -> Result<()> {
        stamp(self.func, addr, null_mut())
    }
    pub(in crate::resident) fn install(g: &mut super::Gpu, step: u32) -> Result<()> {
        g.diagnostics.verify_costs = Some(Self::allocate(g, step, 4096)?.into());
        Ok(())
    }
    pub(in crate::resident) fn install_prefill(g: &mut super::Gpu) -> Result<()> {
        g.diagnostics.prefill_costs = Some(Self::allocate(g, 1, 65536)?.into());
        Ok(())
    }
    fn allocate(g: &mut super::Gpu, step: u32, capacity: usize) -> Result<Self> {
        let mut func = null_mut();
        let mut khz = 0;
        check(unsafe { spud_wall_clock_khz(&mut khz) })?;
        ensure!(khz > 0, "missing device wall clock rate");
        check(unsafe {
            super::hipModuleGetFunction(&mut func, g.module.module(), c"verify_stamp".as_ptr())
        })?;
        let buffer = g.alloc(capacity * 16)?;
        Ok(Self::new(step, func, buffer, khz))
    }
    fn new(step: u32, func: Handle, buffer: super::Span, khz: i32) -> Self {
        Self {
            step,
            sample: false,
            totals: Totals::default(),
            func,
            buffer,
            khz,
            names: vec![],
            groups: vec![],
            previous: vec![],
        }
    }
    pub(in crate::resident) fn reset(&mut self) {
        self.sample = false;
        self.totals = Totals::default();
        self.previous.clear();
        self.names.clear();
        self.groups.clear();
    }
    pub(in crate::resident) fn begin(&mut self, n: usize) {
        self.sample = self.totals.windows.is_multiple_of(u64::from(self.step));
        self.totals.windows += 1;
        self.totals.rows += n as u64;
        self.totals.sampled_windows += u64::from(self.sample);
        self.names.clear();
        self.groups.clear();
    }
    pub(super) fn sampling(&self) -> bool {
        self.sample
    }
    pub(super) fn start(
        &mut self,
        name: &'static CStr,
        stream: Handle,
    ) -> Result<Option<(Handle, u64)>> {
        if self.names.len() >= self.buffer.size() / 16 {
            self.totals.skipped_launches += 1;
            return Ok(None);
        }
        let addr = u64::from(self.buffer.part(self.names.len() * 16, 16));
        stamp(self.func, addr, stream)?;
        self.names.push(name.to_str()?);
        Ok(Some((self.func, addr + 8)))
    }
    pub(in crate::resident) fn routes(
        &mut self,
        rows: &[[u8; 12]],
        strides: [usize; 3],
        grouped: bool,
    ) -> Result<()> {
        let (mut logical, mut reads) = (0, 0);
        // Mirror window_groups. Each chunk owns at most four occurrences
        // of a slot. Every selected rank in ungrouped dispatch reads separately.
        let width = if grouped {
            crate::resident::VERIFY_TILE
        } else {
            1
        };
        ensure!((1..=8).contains(&rows.len()), "invalid verification width");
        let mut pass = [0u8; 256];
        let mut current = [0u64; 4];
        for chunk in rows.chunks(width) {
            let mut seen = [0u8; 256];
            for row in chunk {
                ensure!(
                    row[0] <= 8 && row[1].count_ones() == u32::from(row[0]),
                    "invalid mapped ranks"
                );
                for (rank, &id) in row[4..].iter().enumerate() {
                    let mapped = row[1] & (1 << rank) != 0;
                    let state = seen[id as usize];
                    let prev = usize::from(state & 0x7f);
                    ensure!(
                        prev == 0 || (state & 0x80 != 0) == mapped,
                        "placement changed within tile"
                    );
                    ensure!(prev < width, "invalid expert multiplicity");
                    let fresh = prev == 0;
                    seen[id as usize] = (prev as u8 + 1) | (u8::from(mapped) << 7);
                    let prior = pass[id as usize] as usize;
                    ensure!(prior < rows.len(), "invalid route count");
                    pass[id as usize] += 1;
                    // Move this expert to its next bin without scanning all 256 slots.
                    self.totals.pass_runs[prior] += 1;
                    if prior > 0 {
                        self.totals.pass_runs[prior - 1] -= 1;
                    }
                    self.totals.expert_runs[prev] += 1;
                    if !fresh {
                        self.totals.expert_runs[prev - 1] -= 1;
                    }
                    self.totals.expert_routes += 1;
                    self.totals.expert_groups += u64::from(fresh);
                    if mapped {
                        self.totals.mapped_runs[prev] += 1;
                        if !fresh {
                            self.totals.mapped_runs[prev - 1] -= 1;
                        }
                        current[id as usize / 64] |= 1u64 << (id % 64);
                        logical += 1;
                        reads += usize::from(fresh);
                    }
                }
            }
        }
        let size = strides.iter().sum::<usize>() as u64;
        // forward.rs supplies the layers in order and decode_top8 writes
        // logical IDs, which survive placement changes between windows.
        let layer = self.groups.len();
        if layer == self.previous.len() {
            self.previous.push([0; 4]);
            self.totals.mapped_by_layer.push([0; 9]);
        }
        for row in rows {
            self.totals.mapped_by_layer[layer][usize::from(row[0])] += 1;
        }
        for (old, now) in self.previous[layer].iter_mut().zip(current) {
            self.totals.previous_mapped_bytes += u64::from(old.count_ones()) * size;
            self.totals.repeated_mapped_bytes += u64::from((*old & now).count_ones()) * size;
            *old = now;
        }
        self.totals.logical_bytes += logical * size;
        self.totals.grouped_bytes += reads as u64 * size;
        self.totals.mapped_routes += logical;
        self.totals.mapped_groups += reads as u64;
        self.groups.push(reads);
        Ok(())
    }
    pub(in crate::resident) fn finish(&mut self) -> Result<()> {
        if !self.sample {
            return Ok(());
        }
        self.sample = false;
        let mut stamps = vec![0u64; 2 * self.names.len()];
        self.buffer.part(0, stamps.len() * 8).read(&mut stamps)?;
        self.record(&stamps)
    }
    // No router runs in the fixed-route replay. Report each dispatch
    // independently instead of indexing the per-layer routing histogram.
    #[cfg(test)]
    pub(in crate::resident) fn finish_fixed(&mut self) -> Result<Vec<(&'static str, f64)>> {
        ensure!(self.sample && !self.names.is_empty() && self.totals.skipped_launches == 0);
        self.sample = false;
        let mut stamps = vec![0u64; 2 * self.names.len()];
        self.buffer.part(0, stamps.len() * 8).read(&mut stamps)?;
        let gap = Self::marker_ticks(&stamps);
        let scale = 1000. / f64::from(self.khz);
        self.names
            .iter()
            .zip(stamps.as_chunks::<2>().0)
            .map(|(&name, pair)| {
                ensure!(
                    pair[1] > pair[0],
                    "invalid fixed-route timestamp for {name}"
                );
                Ok((name, (pair[1] - pair[0]).saturating_sub(gap) as f64 * scale))
            })
            .collect()
    }
    fn marker_ticks(stamps: &[u64]) -> u64 {
        // The end marker of a kernel and the start marker of its successor
        // run back to back. Their median spacing estimates one marker.
        let mut gaps: Vec<_> = stamps
            .windows(2)
            .skip(1)
            .step_by(2)
            .filter_map(|p| p[1].checked_sub(p[0]))
            .collect();
        let mid = gaps.len() / 2;
        if mid == 0 {
            0
        } else {
            *gaps.select_nth_unstable(mid).1
        }
    }
    fn record(&mut self, stamps: &[u64]) -> Result<()> {
        let gap = Self::marker_ticks(stamps);
        let scale = 1000. / f64::from(self.khz);
        self.totals.marker_us += gap as f64 * scale;
        let mut layer = 0;
        for (&name, pair) in self.names.iter().zip(stamps.as_chunks::<2>().0) {
            if name == "decode_top8" {
                layer += 1;
            }
            if pair[1] <= pair[0] {
                self.totals.invalid_times += 1;
                continue;
            }
            let us = (pair[1] - pair[0]).saturating_sub(gap) as f64 * scale;
            self.totals.kernels.entry(name).or_default().add(us);
            if !self.groups.is_empty()
                && [
                    "window_gu",
                    "window_down",
                    "routed_gu",
                    "routed_down",
                    "loan_gu",
                    "loan_down",
                ]
                .iter()
                .any(|prefix| name.starts_with(prefix))
            {
                ensure!(
                    layer > 0 && layer <= self.groups.len(),
                    "missing expert routing status"
                );
                self.totals
                    .projections
                    .entry(name)
                    .or_default()
                    .entry(self.groups[layer - 1])
                    .or_default()
                    .add(us);
            }
        }
        Ok(())
    }
    pub(in crate::resident) fn report(&self) -> Result<serde_json::Value> {
        let mut result = serde_json::to_value(&self.totals)?;
        result["interval"] = self.step.into();
        result["group_rows"] = crate::resident::VERIFY_TILE.into();
        result["clock_khz"] = self.khz.into();
        result["buffer_bytes"] = self.buffer.size().into();
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
