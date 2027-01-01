//! Native Windows reports negative HIP event intervals on very short launches.
//! Measure host submission, optionally followed by synchronized completion.
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    ffi::CStr,
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

mod costs;
pub(super) use costs::Costs;

/// One streamed prompt tile at one layer, before any promotion. One physical
/// expert ID per original router rank is enough to reproduce both the sorted
/// pairs and the inverse map. No prompts, scores, activations or weights.
#[derive(Serialize, Deserialize)]
pub(super) struct RouteTrace {
    pub layer: usize,
    pub position: u32,
    pub resident: usize,
    pub ids: Vec<spud_format::ExpertId>,
}

impl RouteTrace {
    fn capture(layer: usize, position: u32, resident: usize, routes: &[u32], mix: &[f32]) -> Self {
        // Qwen4 packs the token index above the eight physical slot bits.
        let ids = mix
            .as_chunks::<16>()
            .0
            .iter()
            .flat_map(|row| {
                row[8..]
                    .iter()
                    .map(|&slot| u16::from(routes[slot as usize].to_le_bytes()[0]))
            })
            .collect();
        Self {
            layer,
            position,
            resident,
            ids,
        }
    }
}

#[derive(Default, Serialize)]
struct Metric {
    calls: u64,
    #[serde(skip_serializing_if = "is_zero")]
    launches: u64,
    bytes: u64,
    host_us: f64,
    max_host_us: f64,
    submit_us: f64,
    sync_us: f64,
}
fn is_zero(n: &u64) -> bool {
    *n == 0
}

// Logical pack traffic for dense 2048-column Q8_0 prompt projections.
// The existing pack_reference operator already owns the kernel timing.
#[derive(Default, Serialize)]
struct Q8Prompt {
    packs: u64,
    consumers: u64,
    input_elements: u64,
    input_bytes: u64,
    packed_bytes: u64,
    max_scratch_bytes: u64,
}

impl Q8Prompt {
    fn record(&mut self, rows: usize, consumers: usize) {
        use super::weights::quant::token_bytes;
        let elements = rows as u64 * 2048;
        let scratch = token_bytes(rows);
        self.packs += 1;
        self.consumers += consumers as u64;
        self.input_elements += elements;
        self.input_bytes += elements * size_of::<f32>() as u64;
        // The 64 guard rows are reserved but never written.
        self.packed_bytes += (scratch - token_bytes(0)) as u64;
        self.max_scratch_bytes = self.max_scratch_bytes.max(scratch as u64);
    }
}

/// Constant space per request. Timing covers only host submission of the
/// activation pack. Do not synchronize the device to collect server metrics.
#[derive(Default, Serialize)]
pub(super) struct PackReport {
    #[serde(flatten)]
    totals: Q8Prompt,
    saved_packs: u64,
    saved_input_bytes: u64,
    saved_packed_bytes: u64,
    pack_host_us: f64,
}

impl PackReport {
    pub(super) fn record(&mut self, rows: usize, consumers: usize, host_us: f64) {
        let before = (self.totals.input_bytes, self.totals.packed_bytes);
        self.totals.record(rows, consumers);
        let saved = (consumers - 1) as u64;
        self.saved_packs += saved;
        self.saved_input_bytes += (self.totals.input_bytes - before.0) * saved;
        self.saved_packed_bytes += (self.totals.packed_bytes - before.1) * saved;
        self.pack_host_us += host_us;
    }
}

#[derive(Default, Serialize)]
struct Tile {
    rows: usize,
    #[serde(flatten)]
    report: PackReport,
}

/// Payload views within reserved staging. No extra memory is allocated.
#[derive(Default, Serialize)]
struct Staging {
    samples: u64,
    uploaded_bytes: u64,
    ring_bytes: usize,
    peak_held_bytes: usize,
    peak_pending_copy_bytes: usize,
}

#[derive(Default, Serialize)]
pub struct Phase {
    tokens: usize,
    operators: BTreeMap<String, BTreeMap<String, Metric>>,
    kernel_costs: costs::Costs,
    staging: Staging,
    q8_prompt: Q8Prompt,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    q8_tiles: Vec<Tile>,
}
#[derive(Default, Serialize)]
pub struct Profile {
    pub sync_kernels: bool,
    pub sync_groups: bool,
    #[serde(skip)]
    trace: Option<BufWriter<File>>,
    #[serde(skip)]
    pub launches: u64,
    prefill: Phase,
    decode: Phase,
    #[serde(skip)]
    decoding: bool,
    #[serde(skip)]
    layer: String,
}

impl Metric {
    fn add_host(&mut self, us: f64, bytes: usize) {
        self.calls += 1;
        self.bytes += bytes as u64;
        self.host_us += us;
        self.max_host_us = self.max_host_us.max(us);
    }
}

// Host intervals can overlap queued GPU work and each other.
#[derive(Default, Serialize)]
pub(super) struct HostCosts {
    prefill: BTreeMap<String, Metric>,
    after_prefill: BTreeMap<String, Metric>,
    #[serde(skip)]
    pub decoding: bool,
}

impl HostCosts {
    pub fn host(&mut self, op: &str, start: Instant, bytes: usize) {
        let us = start.elapsed().as_secs_f64() * 1e6;
        let phase = if self.decoding {
            &mut self.after_prefill
        } else {
            &mut self.prefill
        };
        phase.entry(op.into()).or_default().add_host(us, bytes);
    }
}

impl Profile {
    pub fn new(sync_kernels: bool, trace: Option<File>) -> Self {
        Self {
            sync_kernels,
            sync_groups: trace.is_some(),
            trace: trace.map(BufWriter::new),
            ..Self::default()
        }
    }

    pub fn routes(&mut self, pos: u32, first: usize, routes: &[u32], mix: &[f32]) -> Result<()> {
        if let Some(file) = &mut self.trace {
            let row = RouteTrace::capture(self.layer.parse()?, pos, first, routes, mix);
            serde_json::to_writer(&mut *file, &row)?;
            file.write_all(b"\n")?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        if let Some(file) = &mut self.trace {
            file.flush()?;
        }
        Ok(())
    }

    fn phase(&mut self) -> &mut Phase {
        if self.decoding {
            &mut self.decode
        } else {
            &mut self.prefill
        }
    }
    pub fn begin(&mut self, decoding: bool, count: usize) {
        self.decoding = decoding;
        self.phase().tokens += count;
        if count > 1 {
            self.phase().q8_tiles.push(Tile {
                rows: count,
                ..Default::default()
            });
        }
        self.layer = "input".into();
    }
    pub fn layer(&mut self, layer: String) {
        self.layer = layer;
    }
    pub(super) fn staging(
        &mut self,
        uploaded: usize,
        ring: usize,
        held: usize,
        pending: usize,
    ) -> Result<()> {
        let s = &mut self.phase().staging;
        anyhow::ensure!(
            uploaded <= held && pending <= held && held <= ring,
            "invalid staging occupancy"
        );
        anyhow::ensure!(
            s.samples == 0 || s.ring_bytes == ring,
            "staging capacity changed"
        );
        s.samples += 1;
        s.uploaded_bytes += uploaded as u64;
        s.ring_bytes = ring;
        s.peak_held_bytes = s.peak_held_bytes.max(held);
        s.peak_pending_copy_bytes = s.peak_pending_copy_bytes.max(pending);
        Ok(())
    }
    pub(super) fn q8_prompt(&mut self, rows: usize, consumers: usize, host_us: f64) {
        let phase = self.phase();
        phase.q8_prompt.record(rows, consumers);
        if let Some(tile) = phase.q8_tiles.last_mut() {
            tile.report.record(rows, consumers, host_us);
        }
    }
    fn metric(&mut self, layer: String, op: String) -> &mut Metric {
        self.phase()
            .operators
            .entry(layer)
            .or_default()
            .entry(op)
            .or_default()
    }
    pub fn host(&mut self, op: &str, start: Instant, bytes: usize) {
        let us = start.elapsed().as_secs_f64() * 1e6;
        self.metric(self.layer.clone(), op.into())
            .add_host(us, bytes);
    }
    pub fn kernel(
        &mut self,
        symbol: &'static CStr,
        op: &str,
        launches: u64,
        start: Instant,
        submitted: Instant,
    ) {
        self.launches += launches;
        let done = if self.sync_kernels {
            Instant::now()
        } else {
            submitted
        };
        self.interval(op, start, submitted, done, 0);
        // Group clocks and host copies overlap kernel intervals. Count only
        // the individual HIP launches, using the same timestamps as above.
        self.phase().kernel_costs.record(
            symbol.to_str().unwrap_or("<unknown>"),
            op,
            launches,
            submitted - start,
            done - submitted,
        );
    }
    pub fn interval(
        &mut self,
        op: &str,
        start: Instant,
        submitted: Instant,
        done: Instant,
        launches: u64,
    ) {
        let m = self.metric(self.layer.clone(), op.into());
        m.launches += launches;
        let us = (done - start).as_secs_f64() * 1e6;
        m.calls += 1;
        m.host_us += us;
        m.max_host_us = m.max_host_us.max(us);
        m.submit_us += (submitted - start).as_secs_f64() * 1e6;
        m.sync_us += (done - submitted).as_secs_f64() * 1e6;
    }
}

#[cfg(test)]
mod tests;
