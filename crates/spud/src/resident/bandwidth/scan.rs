//! Read back every fixed allocation in small pieces.
//!
//! WDDM can page part of a slab out while DXGI still reports a comfortable
//! margin. The named regions in the startup probe cover scratch, the output
//! head and the draft, so they miss displaced expert slabs and KV pages.
use super::*;

// Small enough to expose a partly displaced slab, large enough that the
// fence does not dominate a read at VRAM speed.
const PIECE: usize = 32 << 20;
/// KV slabs fall below one piece at small contexts. Shorter spans than this
/// take too little time to tell from launch noise.
const SMALL: usize = 4 << 20;
const REFERENCE_TIME: std::time::Duration = std::time::Duration::from_millis(100);
/// VRAM reads run at 10 to 20 times the PCIe rate. A quarter of the
/// reference sits well clear of both.
const FLOOR: f64 = 0.25;
/// An idle gfx1201 reads 350 to 550 GB/s and displaced memory at most 30.
/// With a lower reference, a quarter of it would let displaced memory pass.
const MIN_REFERENCE: f64 = 200.;
const REFERENCE_TRIES: usize = 5;

#[derive(Clone, Debug, Default, Serialize)]
pub(in crate::resident) struct Scan {
    pub reference_gb_s: f64,
    pub min_gb_s: f64,
    pub median_gb_s: f64,
    pub bytes: u64,
    /// Bytes in pieces that read below a quarter of the reference.
    pub slow_bytes: u64,
    pub elapsed_ms: f64,
}

fn summarize(pieces: &[(usize, f64)], reference: f64, elapsed_ms: f64) -> Scan {
    let mut rates: Vec<_> = pieces.iter().map(|p| p.1).collect();
    rates.sort_unstable_by(f64::total_cmp);
    Scan {
        reference_gb_s: reference,
        min_gb_s: rates.first().copied().unwrap_or(0.),
        median_gb_s: rates.get(rates.len() / 2).copied().unwrap_or(0.),
        bytes: pieces.iter().map(|p| p.0 as u64).sum(),
        slow_bytes: pieces
            .iter()
            .filter(|p| p.1 < reference * FLOOR)
            .map(|p| p.0 as u64)
            .sum(),
        elapsed_ms,
    }
}

/// VRAM read rate on an otherwise empty device. Measure it before loading
/// weights. A rate taken from a loaded worker could itself come from system
/// memory. The buffer exceeds the 64 MiB last-level cache and holds no
/// constant pattern. Reading for a while lets an idle GPU reach its clocks.
/// Other GPU work can starve the probe or displace its buffer, so a low rate
/// is measured again with a new buffer and never used.
pub(in crate::resident) fn reference() -> Result<f64> {
    plausible(|attempt| {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        empty_device_rate()
    })
}

fn plausible(mut read: impl FnMut(usize) -> Result<f64>) -> Result<f64> {
    let mut best = 0f64;
    for attempt in 0..REFERENCE_TRIES {
        best = best.max(read(attempt)?);
        if best >= MIN_REFERENCE {
            return Ok(best);
        }
    }
    anyhow::bail!(
        "VRAM reads at {best:.0} GB/s before loading, expected at least {MIN_REFERENCE:.0}. Close other programs that use the GPU and try again"
    )
}

#[test]
fn a_starved_reference_is_never_used() {
    let mut rates = [17., 26., 460.].into_iter();
    assert_eq!(plausible(|_| Ok(rates.next().unwrap())).unwrap(), 460.);
    let mut tries = 0;
    let error = plausible(|_| {
        tries += 1;
        Ok(17.)
    });
    assert!(error.unwrap_err().to_string().contains("17 GB/s"));
    assert_eq!(tries, REFERENCE_TRIES);
    // Displaced memory fails against the lowest accepted reference.
    assert_eq!(
        summarize(&[(PIECE, 30.)], MIN_REFERENCE, 0.).slow_bytes,
        PIECE as u64
    );
}

fn empty_device_rate() -> Result<f64> {
    let mut gpu = Gpu::open()?;
    let sink = gpu.alloc(SINK)?;
    let src = gpu.alloc(MAX_BYTES)?;
    let mut seed = 173u32;
    let data: Vec<u32> = std::iter::repeat_with(|| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    })
    .take(MAX_BYTES / 4)
    .collect();
    src.upload(&data)?;
    gpu.sync()?;
    let start = Instant::now();
    let mut best = 0f64;
    while start.elapsed() < REFERENCE_TIME {
        best = best.max(measure(&gpu, src, sink, 1)?);
    }
    Ok(best)
}

/// Median time of one launch and its fence, in nanoseconds.
fn timed(gpu: &Gpu, flush: Span, src: Span, sink: Span) -> Result<f64> {
    let read = |span: Span| -> Result<()> {
        launch!(
            gpu,
            c"weight_read_probe",
            span.size() / TILE,
            256,
            span,
            sink
        );
        gpu.sync()
    };
    ensure!(
        disjoint(flush, sink) && disjoint(src, sink),
        "overlapping probe ranges"
    );
    let mut samples = [0.; 5];
    for ns in &mut samples {
        // A small span would otherwise be read from the shader cache, where
        // even system memory looks fast.
        read(flush)?;
        let start = Instant::now();
        read(src)?;
        *ns = start.elapsed().as_nanos() as f64;
    }
    samples.sort_unstable_by(f64::total_cmp);
    Ok(samples[samples.len() / 2])
}

/// Offsets of 32 MiB windows that cover a span, and the new bytes in each.
/// The last window overlaps its neighbour instead of leaving a short tail.
fn windows(size: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<_> = (0..size / PIECE).map(|i| (i * PIECE, PIECE)).collect();
    let tail = size % PIECE;
    if !out.is_empty() && tail >= TILE {
        out.push(((size - PIECE) / TILE * TILE, tail / TILE * TILE));
    }
    out
}

/// Where the checksums go, and what evicts the shader cache before a timed
/// read. Neither may overlap a range that the same launch reads or writes.
fn workspace(scratch: Span) -> (Span, Span) {
    let sink = scratch.part(0, SINK);
    let flush = (scratch.size() - SINK).min(PIECE) / TILE * TILE;
    (sink, scratch.part(SINK, flush))
}

/// The parts of an allocation on either side of the sink. The sink itself
/// stays unread. It is too short to tell its rate from launch noise anyway.
fn around(span: Span, sink: Span) -> Vec<Span> {
    if disjoint(span, sink) {
        return vec![span];
    }
    let (start, end) = (u64::from(span), u64::from(span) + span.size() as u64);
    let before = u64::from(sink).saturating_sub(start) as usize;
    let after = end.saturating_sub(u64::from(sink) + sink.size() as u64) as usize;
    vec![span.part(0, before), span.part(span.size() - after, after)]
}

/// Nothing depends on idle scratch between requests, so its start holds the
/// checksums.
pub(in crate::resident) fn allocations(rt: &Runtime, reference: f64) -> Result<Scan> {
    ensure!(rt.loan.is_none(), "recall expert loans before the scan");
    device(&rt.gpu, rt.scratch, reference)
}

/// Scan each device allocation using separate, idle workspace for the
/// checksum sink. Call only with no live requests or outstanding loans.
pub(in crate::resident) fn device(gpu: &Gpu, scratch: Span, reference: f64) -> Result<Scan> {
    gpu.sync()?;
    ensure!(
        scratch.size() >= SINK + TILE,
        "insufficient probe workspace"
    );
    let start = Instant::now();
    let (sink, flush) = workspace(scratch);
    // Subtract the fixed launch cost, which dominates a short read.
    let fence = timed(gpu, flush, flush.part(0, TILE), sink)?;
    let mut pieces = vec![];
    // One scheduling hiccup must not look like displaced memory.
    let mut add = |bytes, read: &dyn Fn() -> Result<f64>| -> Result<()> {
        let mut rate = read()?;
        if rate < reference * FLOOR {
            rate = rate.max(read()?);
        }
        pieces.push((bytes, rate));
        Ok(())
    };
    let spans = gpu.allocations().iter();
    for span in spans.flat_map(|&span| around(span, sink)) {
        for (offset, bytes) in windows(span.size()) {
            add(bytes, &|| measure(gpu, span.part(offset, PIECE), sink, 1))?;
        }
        if (SMALL..PIECE).contains(&span.size()) {
            let bytes = span.size() / TILE * TILE;
            add(bytes, &|| {
                let ns = timed(gpu, flush, span.part(0, bytes), sink)? - fence;
                Ok((bytes as f64 / ns.max(1.)).min(reference))
            })?;
        }
    }
    ensure!(!pieces.is_empty(), "no allocation to scan");
    Ok(summarize(
        &pieces,
        reference,
        start.elapsed().as_secs_f64() * 1e3,
    ))
}

/// Opt-in diagnostic before the first request. Overlapping tail windows
/// identify slow allocations and cannot be added to estimate byte counts.
#[cfg(any(test, feature = "matrix-trial"))]
pub(in crate::resident) fn regions(gpu: &Gpu, scratch: Span) -> Result<()> {
    gpu.sync()?;
    ensure!(
        scratch.size() >= SINK + TILE,
        "insufficient probe workspace"
    );
    let start = Instant::now();
    let (sink, _) = workspace(scratch);
    for (i, &span) in gpu.allocations().iter().enumerate() {
        for part in around(span, sink) {
            for (offset, _) in windows(part.size()) {
                let probe = part.part(offset, PIECE);
                let rate = measure(gpu, probe, sink, 1)?;
                eprintln!("REGION {i} {} {offset} {rate:.3}", span.size());
            }
        }
    }
    eprintln!("Region probe {:.6} s", start.elapsed().as_secs_f64());
    Ok(())
}

#[test]
fn every_launch_reads_outside_its_sink() {
    let mib = 1 << 20;
    // A scratch view at the start, inside and at the end of its allocation.
    for (offset, spare) in [(0, 3 * mib), (5 * mib, 7 * mib), (40 * mib, 0)] {
        for size in [SINK + TILE, 30 * mib, 994 * mib] {
            let slab = /* SAFETY: synthetic address for layout tests only. */ unsafe { Span::from_addr(1 << 32, offset + size + spare) };
            let (sink, flush) = workspace(slab.part(offset, size));
            assert!(disjoint(flush, sink) && flush.size() >= TILE);
            assert!(disjoint(flush.part(0, TILE), sink));
            let parts = around(slab, sink);
            assert!(parts.iter().all(|&p| disjoint(p, sink)));
            let bytes: usize = parts.iter().map(|p| p.size()).sum();
            assert_eq!(bytes, slab.size() - SINK);
            for p in parts {
                for (at, _) in windows(p.size()) {
                    assert!(disjoint(p.part(at, PIECE), sink));
                }
            }
        }
    }
    let other = /* SAFETY: synthetic address for layout tests only. */ unsafe { Span::from_addr(1 << 40, 8 * mib) };
    let sink = /* SAFETY: synthetic address for layout tests only. */ unsafe { Span::from_addr(1 << 32, SINK) };
    assert_eq!(around(other, sink).len(), 1);
    // Neighbours share no byte, one byte more does.
    assert!(disjoint(
        sink,
        /* SAFETY: synthetic spans only participate in range checks. */
        unsafe { Span::from_addr((1 << 32) + SINK as u64, TILE) }
    ));
    assert!(!disjoint(
        sink,
        /* SAFETY: synthetic spans only participate in range checks. */
        unsafe { Span::from_addr((1 << 32) + SINK as u64 - 1, TILE) }
    ));
}

#[test]
fn windows_cover_the_tail_once() {
    let mib = 1 << 20;
    assert!(windows(31 * mib).is_empty());
    assert_eq!(windows(PIECE), [(0, PIECE)]);
    assert_eq!(windows(PIECE + TILE - 1), [(0, PIECE)]);
    let size = 2 * PIECE + 31 * mib + 5;
    let w = windows(size);
    assert_eq!(w[2], (PIECE + 31 * mib, 31 * mib));
    assert!(w[2].0 + PIECE <= size);
    assert_eq!(w.iter().map(|p| p.1).sum::<usize>(), size - 5);
}

#[test]
fn an_all_spilled_scan_fails_against_the_reference() {
    let pieces = |rates: &[f64]| rates.iter().map(|&r| (PIECE, r)).collect::<Vec<_>>();
    let healthy = summarize(&pieces(&[226., 446., 430.]), 450., 1.);
    assert_eq!((healthy.slow_bytes, healthy.min_gb_s), (0, 226.));
    let one = summarize(&pieces(&[446., 25., 430.]), 450., 1.);
    assert_eq!(one.slow_bytes, PIECE as u64);
    // A relative rule would call this uniform and healthy.
    let all = summarize(&pieces(&[25., 24., 26.]), 450., 1.);
    assert_eq!(all.slow_bytes, all.bytes);
}
