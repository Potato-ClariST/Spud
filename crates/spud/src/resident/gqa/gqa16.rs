//! P3b experiment only. FP32 inputs have their positions applied already.
//! No model dispatch, gated output, RoPE, quantization or serving defaults here.
use anyhow::{Result, ensure};
use std::ops::Range;

const WINDOW: usize = 2048;
const WIDTH: usize = 128;
const QUERY: usize = 32 * WIDTH;
const KV: usize = 2 * 2 * WIDTH;
const PROBES: [usize; 10] = [0, 1, 2046, 2047, 2048, 2049, 4094, 4095, 4096, 4097];

/// `first` counts committed rows. The pending buffer stays separate until all
/// readers have run, so cancellation and full rejection need no undo copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Batch {
    first: usize,
    end: usize,
    window: usize,
}

impl Batch {
    fn new(first: usize, end: usize, window: usize) -> Result<Self> {
        // Keep all HIP row and word offsets representable as unsigned ints.
        ensure!(first < end && end <= 1 << 20 && matches!(window, 0 | WINDOW));
        Ok(Self { first, end, window })
    }

    /// Relative pending rows. Never let two blocks write the same cache slot.
    fn retained(self, accepted: usize) -> Result<Range<usize>> {
        ensure!(accepted <= self.end - self.first);
        let skip = if self.window == 0 {
            0
        } else {
            accepted.saturating_sub(self.window)
        };
        Ok(skip..accepted)
    }

    fn slot(self, p: usize) -> usize {
        if self.window == 0 { p } else { p % self.window }
    }
}

/// One ordered execution of an immutable set of probes. Validate the same
/// positions that will be uploaded, before partitioning them across batches.
#[derive(Clone, Copy)]
struct Cursor<'a> {
    ids: &'a [u32],
    total: usize,
    window: usize,
    committed: usize,
    staged: Option<Batch>,
}

impl<'a> Cursor<'a> {
    fn new(ids: &'a [u32], total: usize, window: usize) -> Result<Self> {
        Batch::new(0, total, window)?;
        ensure!(
            ids.last().is_some_and(|&p| (p as usize) < total)
                && ids.windows(2).all(|w| w[0] < w[1]),
            "GQA16 probe positions must be strictly increasing and inside the KV sequence"
        );
        Ok(Self {
            ids,
            total,
            window,
            committed: 0,
            staged: None,
        })
    }

    // This prototype owns disjoint FP32 query, u32 position, committed KV,
    // staged KV and output buffers. In particular a partial commit cannot
    // overwrite the source rows of a later replay.
    fn buffers(self, spans: [(u64, usize); 5]) -> Result<()> {
        let queries = self.ids.len() * QUERY * 4;
        let slots = if self.window == 0 {
            self.total
        } else {
            self.window
        };
        let required = [
            queries,
            self.ids.len() * 4,
            slots * KV * 4,
            self.total * KV * 4,
            queries,
        ];
        for (i, (addr, len)) in spans.into_iter().enumerate() {
            ensure!(
                addr != 0 && addr.is_multiple_of(4) && len >= required[i],
                "invalid GQA16 buffer {i}"
            );
            let Some(end) = addr.checked_add(len as u64) else {
                anyhow::bail!("GQA16 buffer {i} overflows");
            };
            for &(other, bytes) in &spans[..i] {
                ensure!(
                    end <= other || other + bytes as u64 <= addr,
                    "overlapping GQA16 buffers"
                );
            }
        }
        Ok(())
    }

    fn begin(&mut self, b: Batch) -> Result<Range<usize>> {
        ensure!(
            self.staged.is_none()
                && b.first == self.committed
                && b.window == self.window
                && b.first < b.end
                && b.end <= self.total,
            "invalid GQA16 batch or stale prefix"
        );
        let from = self.ids.partition_point(|&p| (p as usize) < b.first);
        let to = self.ids.partition_point(|&p| (p as usize) < b.end);
        ensure!(to - from <= 65535, "too many GQA16 probe rows");
        self.staged = Some(b);
        Ok(from..to)
    }

    fn finish(&mut self, b: Batch, accepted: usize) -> Result<Range<usize>> {
        ensure!(
            self.staged == Some(b),
            "GQA16 commit does not match the pending batch"
        );
        let rows = b.retained(accepted)?;
        self.committed += accepted;
        self.staged = None;
        Ok(rows)
    }
}

#[test]
fn invalid_probe_positions_and_buffers() -> Result<()> {
    for ids in [&[][..], &[1, 0], &[1, 1], &[2], &[u32::MAX]] {
        assert!(Cursor::new(ids, 2, WINDOW).is_err());
    }
    assert!(Cursor::new(&[0], 0, WINDOW).is_err());
    assert!(Cursor::new(&[0], (1 << 20) + 1, WINDOW).is_err());
    assert!(Cursor::new(&[0], 2, 1).is_err());
    let mut address = 4096u64;
    let spans = [32768usize, 8, 2048 * 2048, 4096, 32768].map(|bytes| {
        let base = address;
        address += bytes as u64;
        (base, bytes)
    });
    let cursor = Cursor::new(&[0, 1], 2, WINDOW)?;
    cursor.buffers(spans)?;
    for i in 0..spans.len() {
        let mut short = spans;
        short[i].1 -= 1;
        assert!(cursor.buffers(short).is_err());
    }
    for addr in [0, 7, u64::MAX - 3, spans[2].0, spans[4].0 - 4092] {
        let mut bad = spans;
        bad[3].0 = addr;
        assert!(cursor.buffers(bad).is_err());
    }
    let ids: Vec<u32> = (0..65536).collect();
    let mut cursor = Cursor::new(&ids, ids.len(), 0)?;
    assert!(cursor.begin(Batch::new(0, 65536, 0)?).is_err());
    assert_eq!(cursor.begin(Batch::new(0, 65535, 0)?)?, 0..65535);
    Ok(())
}

#[test]
fn stale_prefix_and_invalid_commit() -> Result<()> {
    let mut cursor = Cursor::new(&[2047, 2048, 2049], 2050, WINDOW)?;
    let prefix = Batch::new(0, 2047, WINDOW)?;
    let tail = Batch::new(2047, 2050, WINDOW)?;
    assert!(cursor.begin(tail).is_err());
    assert!(cursor.begin(Batch::new(0, 2051, WINDOW)?).is_err());
    assert!(cursor.begin(Batch::new(0, 2047, 0)?).is_err());
    assert!(cursor.begin(prefix)?.is_empty()); // no probes in this KV prefix
    assert!(cursor.begin(prefix).is_err());
    assert_eq!(cursor.finish(prefix, 2047)?, 0..2047);
    assert_eq!(cursor.begin(tail)?, 0..3);
    assert!(cursor.finish(prefix, 0).is_err());
    assert!(cursor.finish(tail, 4).is_err());
    assert!(cursor.finish(tail, 0)?.is_empty());
    assert_eq!(cursor.committed, 2047);
    assert!(cursor.finish(tail, 1).is_err());
    assert_eq!(cursor.begin(tail)?, 0..3);
    assert_eq!(cursor.finish(tail, 1)?, 0..1);
    assert!(cursor.begin(tail).is_err());
    assert_eq!(cursor.begin(Batch::new(2048, 2050, WINDOW)?)?, 1..3);
    Ok(())
}

#[test]
fn ring_boundaries_and_rollback() -> Result<()> {
    for window in [0, WINDOW] {
        let mut slots = vec![None; if window == 0 { 4098 } else { window }];
        let mut first = 0;
        for end in [2047, 2048, 2049, 4095, 4096, 4097, 4098] {
            let proposal = Batch::new(first, 4098, window)?;
            assert!(proposal.retained(0)?.is_empty());
            assert!(proposal.retained(4099 - first).is_err());
            let accepted = end - first;
            for i in proposal.retained(accepted)? {
                let p = first + i;
                slots[proposal.slot(p)] = Some(p);
            }
            let visible = if window == 0 { end } else { end.min(window) };
            assert_eq!(slots.iter().flatten().count(), visible);
            for p in end - visible..end {
                assert_eq!(slots[proposal.slot(p)], Some(p));
            }
            first = end;
        }
        let all = Batch::new(0, 4098, window)?;
        let mut once = vec![None; slots.len()];
        for p in all.retained(4098)? {
            assert!(once[all.slot(p)].replace(p).is_none());
        }
        assert_eq!(once, slots);
    }
    Ok(())
}

struct Sample {
    positions: Vec<u32>,
    lanes: Vec<usize>,
    q: Vec<f32>,
    kv: Vec<f32>,
}

impl Sample {
    /// Same inputs as tests/p3/gqa16.py. Compute every score independently
    /// below instead of grouping repeated keys like the Python oracle.
    fn sparse() -> Self {
        let mut q = vec![0.; PROBES.len() * QUERY];
        let mut kv = vec![0.; 4098 * KV];
        for (r, &p) in PROBES.iter().enumerate() {
            for h in 0..32 {
                let i = r * QUERY + h * WIDTH;
                q[i] = (h % 16) as f32 - 8.;
                q[i + 63] = ((p + h) % 7) as f32 - 3.;
                q[i + 127] = ((5 * h + p) % 11) as f32 - 5.;
            }
        }
        for p in 0..4098 {
            for h in 0..2 {
                let i = p * KV + h * 2 * WIDTH;
                kv[i] = ((p + 3 * h) % 7) as f32 - 3.;
                kv[i + 63] = ((5 * p + h) % 7) as f32 - 3.;
                kv[i + 127] = ((3 * p + h) % 7) as f32 - 3.;
                kv[i + WIDTH] = p as f32 / 4096.;
                kv[i + WIDTH + 63] = (2. * h as f32 - 1.) * (1 + p % 13) as f32 / 16.;
                kv[i + WIDTH + 127] = ((11 * p + h) % 31) as f32 - 15.;
            }
        }
        Self {
            positions: PROBES.map(|p| p as u32).to_vec(),
            lanes: vec![0, 63, 127],
            q,
            kv,
        }
    }

    fn reference(&self, window: usize) -> Vec<f32> {
        let mut output = vec![0.; self.q.len()];
        for (r, &p) in self.positions.iter().enumerate() {
            let end = p as usize + 1;
            let begin = if window == 0 {
                0
            } else {
                end.saturating_sub(window)
            };
            for h in 0..32 {
                let qi = r * QUERY + h * WIDTH;
                let mut sum = [0f64; WIDTH];
                let mut mass = 0.;
                for j in begin..end {
                    let ki = j * KV + h / 16 * 2 * WIDTH;
                    let dot = self
                        .lanes
                        .iter()
                        .map(|&d| f64::from(self.q[qi + d]) * f64::from(self.kv[ki + d]))
                        .sum::<f64>();
                    // Synthetic logits are bounded, so a direct f64 sum is safe.
                    let w = (dot / (WIDTH as f64).sqrt()).exp();
                    mass += w;
                    for &d in &self.lanes {
                        sum[d] += w * f64::from(self.kv[ki + WIDTH + d]);
                    }
                }
                for &d in &self.lanes {
                    output[qi + d] = (sum[d] / mass) as f32;
                }
            }
        }
        output
    }
}

#[test]
fn scalar_matches_python_boundary_probes() {
    let sample = Sample::sparse();
    // tests/p3/gqa16.py, boundary heads 15 and 16, positions 2048 and 4097.
    let global = sample.reference(0);
    let local = sample.reference(WINDOW);
    assert_eq!(global[..4 * QUERY], local[..4 * QUERY]);
    for (row, g, l) in [
        (4, 0.24999048571258567_f64, 0.02505822185732813_f64),
        (9, 0.5002671591626773, -0.08607998515254375),
    ] {
        assert_eq!(global[row * QUERY + 15 * WIDTH], g as f32);
        assert_eq!(local[row * QUERY + 16 * WIDTH + 127], l as f32);
    }
}

#[cfg(feature = "replay")]
use super::{Gpu, Span};

#[cfg(feature = "replay")]
struct Device<'a> {
    cursor: Cursor<'a>,
    query: Span,
    positions: Span,
    cache: Span,
    pending: Span,
    output: Span,
}

#[cfg(feature = "replay")]
impl<'a> Device<'a> {
    fn new(sample: &'a Sample, window: usize, spans: [Span; 5]) -> Result<Self> {
        let cursor = Cursor::new(&sample.positions, sample.kv.len() / KV, window)?;
        ensure!(
            sample.kv.len().is_multiple_of(KV) && sample.q.len() == cursor.ids.len() * QUERY,
            "incomplete GQA16 sample rows"
        );
        cursor.buffers(spans.map(|s| (u64::from(s), s.size())))?;
        let [query, positions, cache, pending, output] = spans;
        query.upload(&sample.q)?;
        positions.upload(cursor.ids)?;
        pending.upload(&sample.kv)?;
        Ok(Self {
            cursor,
            query,
            positions,
            cache,
            pending,
            output,
        })
    }

    fn reset(&mut self) -> Result<()> {
        ensure!(self.cursor.staged.is_none(), "unresolved GQA16 batch");
        self.cache.clear()?;
        self.cursor.committed = 0;
        Ok(())
    }

    fn attend(&mut self, g: &Gpu, b: Batch, heads: usize) -> Result<()> {
        let kernel = match heads {
            16 => c"gqa16_all",
            8 => c"gqa16_half",
            _ => anyhow::bail!("invalid GQA16 tile"),
        };
        // Advance host state only after the corresponding launch succeeds.
        let mut next = self.cursor;
        let probes = next.begin(b)?;
        if probes.is_empty() {
            self.cursor = next;
            return Ok(());
        }
        let (from, n) = (probes.start, probes.len());
        let pending = self.pending.floats(b.first * KV, (b.end - b.first) * KV);
        grid!(
            g,
            kernel,
            32 / heads,
            n,
            heads * 32,
            self.query.floats(from * QUERY, n * QUERY),
            self.positions.part(from * 4, n * 4),
            self.cache,
            pending,
            b.first as u32,
            b.end as u32,
            b.window as u32,
            self.output.floats(from * QUERY, n * QUERY)
        );
        self.cursor = next;
        Ok(())
    }

    fn commit(&mut self, g: &Gpu, b: Batch, accepted: usize) -> Result<()> {
        let mut next = self.cursor;
        let rows = next.finish(b, accepted)?;
        if rows.is_empty() {
            self.cursor = next;
            return Ok(());
        }
        launch!(
            g,
            c"gqa16_commit",
            rows.len(),
            128,
            self.cache,
            self.pending.floats(b.first * KV, accepted * KV),
            b.first as u32,
            rows.start as u32,
            b.window as u32
        );
        self.cursor = next;
        Ok(())
    }

    fn verify_cache(&self, b: Batch, kv: &[f32]) -> Result<()> {
        ensure!(
            self.cursor.staged.is_none()
                && self.cursor.committed == b.end
                && self.cursor.window == b.window
                && kv.len() >= b.end * KV
        );
        let mut actual = vec![0f32; self.cache.size() / 4];
        self.cache.read(&mut actual)?;
        let start = if b.window == 0 {
            0
        } else {
            b.end.saturating_sub(b.window)
        };
        for p in start..b.end {
            let i = b.slot(p) * KV;
            ensure!(
                actual[i..i + KV] == kv[p * KV..(p + 1) * KV],
                "wrong KV row {p}"
            );
        }
        Ok(())
    }
}

#[cfg(feature = "replay")]
#[test]
#[ignore = "requires native gfx1201 and replay kernels"]
fn device_gqa16_matches_reference() -> Result<()> {
    let mut g = Gpu::open()?;
    let values = |n: usize| {
        (0..n)
            .map(|i| ((i * 19 + i / 13) % 127) as f32 / 64. - 1.)
            .collect()
    };
    let dense = Sample {
        positions: vec![0, 7, 8, 16],
        lanes: (0..WIDTH).collect(),
        q: values(4 * QUERY),
        kv: values(17 * KV),
    };
    for sample in [dense, Sample::sparse()] {
        let total = sample.kv.len() / KV;
        let split: &[usize] = if total == 17 {
            &[7, 9, 17]
        } else {
            &[2047, 2050, 4095, 4098]
        };
        let query = g.alloc(sample.q.len() * 4)?;
        let positions = g.alloc(sample.positions.len() * 4)?;
        let pending = g.alloc(sample.kv.len() * 4)?;
        let output = g.alloc(query.size())?;
        for window in [0, WINDOW] {
            let capacity = if window == 0 { total } else { window };
            let cache = g.alloc(capacity * KV * 4)?;
            let mut device =
                Device::new(&sample, window, [query, positions, cache, pending, output])?;
            let expected = sample.reference(window);
            let mut baseline = None;
            for heads in [16, 8] {
                for ends in [std::slice::from_ref(&total), split] {
                    device.reset()?;
                    output.upload(&vec![f32::NAN; expected.len()])?;
                    let mut first = 0;
                    for &end in ends {
                        let batch = Batch::new(first, end, window)?;
                        device.attend(&g, batch, heads)?;
                        if first == 4095 {
                            // Reject, accept only the first row, then replay the suffix.
                            device.commit(&g, batch, 0)?;
                            device.verify_cache(Batch::new(0, first, window)?, &sample.kv)?;
                            device.attend(&g, batch, heads)?;
                            device.commit(&g, batch, 1)?;
                            first += 1;
                            device.verify_cache(Batch::new(0, first, window)?, &sample.kv)?;
                            device.attend(&g, Batch::new(first, end, window)?, heads)?;
                        }
                        device.commit(&g, Batch::new(first, end, window)?, end - first)?;
                        first = end;
                    }
                    device.verify_cache(Batch::new(0, total, window)?, &sample.kv)?;
                    let mut actual = vec![0f32; expected.len()];
                    output.read(&mut actual)?;
                    let mut peak = 0f32;
                    for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                        let delta = (got - want).abs();
                        ensure!(delta <= 1e-4, "GQA16 error at {i}: {got} vs {want}");
                        peak = peak.max(delta);
                    }
                    let bits = actual.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                    ensure!(
                        baseline.get_or_insert_with(|| bits.clone()) == &bits,
                        "GQA16 split or tile changed arithmetic"
                    );
                    eprintln!(
                        "GQA16 rows={total} window={window} heads={heads} batches={} max_abs={peak:e}",
                        ends.len()
                    );
                }
            }
        }
    }
    Ok(())
}
