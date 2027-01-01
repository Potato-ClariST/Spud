//! Optional startup diagnostic. Only run before the first prompt or scratch loan.
pub(super) mod scan;
use super::{Gpu, Runtime, Span, gpu::HostWeights, mtp::Mtp};
use crate::{hip, plan};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, hint::black_box, io::Write, time::Instant};

// Each 256-lane block reads 64 KiB and writes 1 KiB of checksums.
const TILE: usize = 64 << 10;
const MAX_BYTES: usize = 128 << 20;
const SINK: usize = MAX_BYTES / 64;

#[derive(Serialize)]
struct Reserved {
    gpu_required: u64,
    host_required: u64,
    server_overhead: u64,
    host_with_server: u64,
    host_scratch: u64,
    ple_cache_and_staging: u64,
    expert_staging: u64,
    host_staging: u64,
}

// Requested payload bytes of live allocations, excluding allocator rounding.
// Mapped pages are pinned too. Only pinned_only excludes the mapped subset.
#[derive(Serialize)]
struct Owners {
    gpu_fixed: u64,
    host_experts: u64,
    mapped_experts: u64,
    mapped_embedding: u64,
    pageable_experts: u64,
    mapped_mailbox: u64,
    mapped_routing: u64,
    pinned_exchange: u64,
    pageable_exchange: u64,
    pinned_staging: u64,
    mapped_total: u64,
    pinned_only: u64,
    pinned_total: u64,
}

#[derive(Serialize)]
struct Observed {
    dxgi_used: u64,
    dxgi_budget: u64,
    host_free: u64,
    working_set: u64,
    private_bytes: u64,
    process_peak_working_set: u64,
    process_peak_commit: u64,
}

#[derive(Serialize)]
struct Allocations {
    schema: u32,
    units: &'static str,
    scope: &'static str,
    reserved: Reserved,
    owners: Owners,
    observed: Observed,
}

fn sum<const N: usize>(bytes: [u64; N]) -> Result<u64> {
    bytes
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .context("allocation byte count overflow")
}

/// Snapshot before any request-local pool or sampled verification rows.
/// Do not charge borrowed GPU views, mapped aliases or traffic counters.
pub(super) fn allocations(
    rt: &Runtime,
    p: &plan::Placement,
    elastic: bool,
    live: &hip::Readings,
) -> Result<()> {
    let mut mapped_experts = 0;
    let mut pageable_experts = 0;
    for matrix in rt.weights.layers.iter().flat_map(|l| l.host.values()) {
        if let Some(extra) = &matrix.overflow {
            pageable_experts = sum([pageable_experts, extra.len() as u64])?;
        }
        match &matrix.data {
            // Include the full owner even when tuning exposes only a suffix.
            HostWeights::Mapped(owner, _, _) => {
                mapped_experts = sum([mapped_experts, owner.allocated_bytes()?])?;
            }
            HostWeights::Pageable(data) => {
                pageable_experts = sum([pageable_experts, data.len() as u64])?;
            }
        }
    }
    let host_experts = sum([mapped_experts, pageable_experts])?;
    ensure!(
        host_experts == rt.weights.host_bytes as u64,
        "host expert owner mismatch"
    );
    let mapped_mailbox = rt.pinned.mapped_bytes()?;
    let mapped_routing = rt
        .routing
        .as_ref()
        .map_or(Ok(0), |(owner, _)| owner.allocated_bytes())?;
    let (pinned_exchange, pageable_exchange) = rt.pinned.batch.allocation()?;
    let pinned_staging = rt.stream.as_ref().map_or(Ok(0), |s| s.pinned_bytes())?;
    let mapped_embedding = rt
        .weights
        .global
        .host
        .get("token_embd.weight")
        .map_or(0, |matrix| matrix.data.len() as u64);
    ensure!(
        mapped_embedding == p.mapped_embedding,
        "embedding owner mismatch"
    );
    let mapped_total = sum([
        mapped_experts,
        mapped_embedding,
        mapped_mailbox,
        mapped_routing,
    ])?;
    let pinned_only = sum([pinned_exchange, pinned_staging])?;
    let server_overhead = plan::balance::server_overhead(p.reserve.mutable_bytes(), elastic);
    let record = Allocations {
        schema: 1,
        units: "bytes",
        scope: "post_load",
        reserved: Reserved {
            gpu_required: p.gpu_required,
            host_required: p.host_required,
            server_overhead,
            host_with_server: sum([p.host_required, server_overhead])?,
            host_scratch: p.reserve.host_scratch,
            ple_cache_and_staging: p.reserve.ple_cache_and_staging,
            expert_staging: p.reserve.expert_staging,
            host_staging: p.reserve.host_staging,
        },
        owners: Owners {
            gpu_fixed: rt.gpu.bytes as u64,
            host_experts,
            mapped_experts,
            mapped_embedding,
            pageable_experts,
            mapped_mailbox,
            mapped_routing,
            pinned_exchange,
            pageable_exchange,
            pinned_staging,
            mapped_total,
            pinned_only,
            pinned_total: sum([mapped_total, pinned_only])?,
        },
        observed: Observed {
            dxgi_used: live.dxgi_used,
            dxgi_budget: live.dxgi_budget,
            host_free: live.host_free,
            working_set: live.working_set,
            private_bytes: live.private_bytes,
            process_peak_working_set: live.peak_working_set,
            process_peak_commit: live.peak_commit,
        },
    };
    let mut stderr = std::io::stderr().lock();
    stderr.write_all(b"Startup allocations ")?;
    serde_json::to_writer(&mut stderr, &record)?;
    writeln!(stderr)?;
    Ok(())
}

// Amortize the host fence over independent launches. Keep a separate
// single-sweep measurement for comparison and for the mapped-host control.
const DEVICE_SWEEPS: usize = 4;
/// The probe writes its checksums while other groups still read.
fn disjoint(a: Span, b: Span) -> bool {
    let end = |s: Span| u64::from(s) + s.size() as u64;
    end(a) <= u64::from(b) || end(b) <= u64::from(a)
}

fn measure(gpu: &Gpu, src: Span, sink: Span, sweeps: usize) -> Result<f64> {
    let blocks = src.size().min(MAX_BYTES) / TILE;
    ensure!(
        (1..=DEVICE_SWEEPS).contains(&sweeps)
            && blocks > 0
            && blocks * 1024 <= sink.size()
            && disjoint(src, sink)
            && u64::from(src).is_multiple_of(16),
        "invalid bandwidth probe span"
    );
    let sweep = || -> Result<()> {
        for _ in 0..sweeps {
            launch!(gpu, c"weight_read_probe", blocks, 256, src, sink);
        }
        gpu.sync()
    };
    sweep()?; // Warm up the kernel and drain earlier work outside the timer.
    let mut samples = [0.; 3];
    for rate in &mut samples {
        let start = Instant::now();
        sweep()?;
        *rate = (blocks * TILE * sweeps) as f64 / start.elapsed().as_nanos().max(1) as f64;
    }
    samples.sort_unstable_by(f64::total_cmp);
    Ok(samples[1])
}

fn gpu_rates<'a>(
    rates: &'a BTreeMap<&'static str, f64>,
) -> impl Iterator<Item = (&'static str, f64)> + 'a {
    // Compare regions on this device. The mapped host control is never expected
    // to run at VRAM speed and must not influence the reference.
    rates
        .iter()
        .filter(|(k, _)| **k != "mapped_host")
        .map(|(&k, &v)| (k, v))
}

const ROW_BYTES: usize = crate::plan::EXCHANGE_FLOATS as usize * size_of::<f32>();
const SAMPLES: usize = 3;

fn transfer_rates(bytes: usize, mut ns: [u128; SAMPLES]) -> Value {
    ns.sort_unstable();
    if ns[0] == 0 {
        return json!({"status":"unknown", "reason":"timer_resolution"});
    }
    // Bytes per nanosecond are decimal GB/s.
    let rate = |i: usize| bytes as f64 / ns[i] as f64;
    json!({"min_gb_s":rate(SAMPLES - 1), "median_gb_s":rate(SAMPLES / 2), "max_gb_s":rate(0)})
}

fn sample(bytes: usize, mut op: impl FnMut() -> Result<()>) -> Result<Value> {
    op()?;
    let mut ns = [0; SAMPLES];
    for elapsed in &mut ns {
        let start = Instant::now();
        op()?;
        *elapsed = start.elapsed().as_nanos();
    }
    Ok(transfer_rates(bytes, ns))
}

// Measure one exchange row and one bounded prompt batch. Both buffers are
// idle after the last region probe has synchronized the device. Never borrow
// mapped weights, the coherent decode mailbox, or scratch outside this span.
fn transfer_case(rt: &mut Runtime, scratch: Span, rows: usize) -> Result<Value> {
    let bytes = rows * ROW_BYTES;
    let gpu = &rt.gpu;
    let batch = rt.pinned.batch.data();
    if rows == 0 || bytes > scratch.size() || bytes > size_of_val(batch) {
        return Ok(json!({"status":"unknown", "reason":"insufficient_workspace"}));
    }
    let host = &mut batch[..bytes / size_of::<f32>()];
    let device = scratch.part(0, bytes);
    let pattern = |i: usize| f32::from_bits(1_f32.to_bits() ^ i as u32);
    for (i, x) in host.iter_mut().enumerate() {
        *x = pattern(i);
    }
    // This single-thread scan includes CPU cache effects, especially at one row.
    let scan = sample(bytes, || {
        let checksum = black_box(&*host).iter().fold(0, |s, x| s ^ x.to_bits());
        black_box(checksum);
        Ok(())
    })?;
    let upload = sample(bytes, || {
        device.upload(host)?;
        gpu.sync()
    })?;
    host.fill(0.);
    let download = sample(bytes, || {
        device.read(host)?;
        gpu.sync()
    })?;
    let intact = host.iter().enumerate().all(|(i, &x)| x == pattern(i));
    host.fill(0.);
    device.clear()?;
    gpu.sync()?;
    ensure!(intact, "pinned transfer round trip mismatch");
    Ok(json!({"rows":rows, "bytes":bytes, "cpu_pinned_scan":scan,
              "pinned_h2d":upload, "pinned_d2h":download}))
}

#[derive(Default)]
pub(super) struct Probe {
    pub slow_regions: Vec<&'static str>,
    pub min_gpu_gb_s: Option<f64>,
    pub head_ratio: Option<f64>,
    pub mapped_gb_s: Option<f64>,
}

impl Probe {
    /// `cached` regions are small enough to be read from the GPU's last-level
    /// cache. That is not 4 times faster than VRAM, so they still take part
    /// in the severe test, but they are no reference for the output head.
    fn from_rates(rates: &BTreeMap<&'static str, f64>, cached: &[&str]) -> Self {
        let peak = gpu_rates(rates).map(|(_, v)| v).fold(0., f64::max);
        let vram = gpu_rates(rates)
            .filter(|(k, _)| !cached.contains(k))
            .map(|(_, v)| v)
            .fold(0., f64::max);
        Self {
            slow_regions: gpu_rates(rates)
                .filter_map(|(k, v)| (v < peak / 4.).then_some(k))
                .collect(),
            min_gpu_gb_s: gpu_rates(rates).map(|(_, v)| v).reduce(f64::min),
            head_ratio: rates
                .get("target_head")
                .filter(|_| vram > 0.)
                .map(|v| v / vram),
            mapped_gb_s: rates.get("mapped_host").copied(),
        }
    }

    pub fn require(&self, minimum: u32) -> Result<()> {
        if minimum > 0 {
            let min = self.min_gpu_gb_s.context("GPU read probe unavailable")?;
            ensure!(
                min >= minimum as f64,
                "Slowest GPU read {min:.2} GB/s is below the requested {minimum} GB/s"
            );
        }
        Ok(())
    }
}

/// Measure the loaded regions separately from the mapped-host control.
pub(super) fn check(
    rt: &mut Runtime,
    draft: Option<&Mtp>,
    experts: usize,
    transfers: bool,
) -> Result<Probe> {
    let start = Instant::now();
    // Runtime has already split off routing tables, staging, and MTP inputs.
    // Keep both writes within unused scratch. Never touch recurrent or KV state.
    ensure!(
        rt.scratch.size() >= SINK + TILE,
        "insufficient probe workspace"
    );
    let sink = rt.scratch.part(0, SINK);
    let scratch = rt
        .scratch
        .part(SINK, (rt.scratch.size() - SINK).min(MAX_BYTES));
    scratch.clear()?;
    let mut rates = BTreeMap::new();
    let mut regions = vec![
        ("scratch", scratch),
        ("target_head", rt.weights.global.get("output.weight")),
    ];
    if let Some(mtp) = draft {
        for (name, src) in ["draft_gate", "draft_up", "draft_down"]
            .into_iter()
            .zip(mtp.expert_weights())
        {
            regions.push((name, src));
        }
    }
    let cached: Vec<_> = regions
        .iter()
        .filter(|(_, src)| src.size() < MAX_BYTES)
        .map(|r| r.0)
        .collect();
    // Preserve the old order and warmup before the batched diagnostic.
    // No retries based on observed speed. All device regions must qualify.
    measure(&rt.gpu, scratch, sink, 1)?;
    let mut single = BTreeMap::new();
    for &(name, src) in &regions {
        single.insert(name, measure(&rt.gpu, src, sink, 1)?);
    }
    for (name, src) in regions {
        rates.insert(name, measure(&rt.gpu, src, sink, DEVICE_SWEEPS)?);
    }
    if let Some(host) = rt.weights.layers.iter().find_map(|l| {
        l.host
            .get("ffn_gate_exps.weight")?
            .data
            .device()
            .filter(|s| s.size() >= TILE)
    }) {
        rates.insert("mapped_host", measure(&rt.gpu, host, sink, 1)?);
    }
    let probe = Probe::from_rates(&rates, &cached);
    eprintln!(
        "Startup bandwidth {}",
        serde_json::json!({
            "gpu_experts": experts, "prefill_tile": rt.tile, "gb_s": rates, "slow_regions": probe.slow_regions,
            "min_gpu_gb_s":probe.min_gpu_gb_s,"device_sweeps_per_sync":DEVICE_SWEEPS,
            "single_gpu_gb_s":single,"single_min_gpu_gb_s":Probe::from_rates(&single, &cached).min_gpu_gb_s,
            "head_to_peak":probe.head_ratio, "elapsed_ms": start.elapsed().as_secs_f64() * 1000.
        })
    );
    if transfers {
        // This diagnostic runs after loading, so its own peak is the reference.
        let peak = gpu_rates(&single).map(|(_, v)| v).fold(0., f64::max);
        eprintln!("Startup residency {}", json!(scan::allocations(rt, peak)?));
        if rt.pinned.batch.allocation()?.1 != 0 {
            eprintln!(
                "Startup transfers {}",
                json!({"status":"unknown","reason":"pageable_exchange"})
            );
            return Ok(probe);
        }
        let start = Instant::now();
        let small = transfer_case(rt, scratch, 1)?;
        let rows = rt
            .tile
            .min(MAX_BYTES / ROW_BYTES)
            .min(scratch.size() / ROW_BYTES);
        let large = if rows > 1 {
            transfer_case(rt, scratch, rows)?
        } else {
            json!({"status":"unknown", "reason":"no_larger_batch"})
        };
        eprintln!(
            "Startup transfers {}",
            json!({
                "warmup":1, "samples":SAMPLES, "small":small, "large":large,
                "elapsed_ms":start.elapsed().as_secs_f64() * 1000.
            })
        );
    }
    Ok(probe)
}

#[cfg(test)]
mod tests;
