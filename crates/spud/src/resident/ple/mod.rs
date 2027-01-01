use anyhow::{Context, Result, ensure};
use spud_format::{
    graph::ROWS,
    layout::{Encoding, PAGE},
};
use spud_reference::{Model, quant};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::{collections::HashMap, ffi::c_void, os::windows::io::AsRawHandle, ptr, time::Instant};

unsafe extern "C" {
    fn spud_pages_open(file: *mut c_void, capacity: u32, out: *mut *mut c_void) -> u32;
    fn spud_pages_begin(r: *mut c_void, indices: *const u32, count: u32, depth: u32) -> u32;
    fn spud_pages_end(r: *mut c_void, pages: *mut *const u8) -> u32;
    fn spud_pages_close(r: *mut c_void);
}
fn check(code: u32) -> Result<()> {
    if code != 0 {
        return Err(std::io::Error::from_raw_os_error(code as i32).into());
    }
    Ok(())
}

const BATCH: usize = 256;
const ACTIVE: usize = 16;
// Reserve space for 32 OVERLAPPED arrays, positions, tags and queues.
// All bank pages plus the compressed-page cache stay inside the same 64 MiB.
const fn slots(active: usize, batch: usize) -> usize {
    16384 - 2 * active * batch - 192
}
const SLOTS: usize = slots(ACTIVE, BATCH);

mod cache;
mod decode;
mod pipeline;
mod verify;
use cache::*;
use decode::*;
pub(super) use pipeline::*;
pub(super) use verify::verify_for_serving;
fn lane_depths(depth: u32, pages: usize, batch: usize) -> impl Iterator<Item = u32> {
    let lanes = pages.div_ceil(batch) as u32;
    (0..lanes).map(move |i| depth / lanes + u32::from(i < depth % lanes))
}

// SAFETY: each native reader has its own reopened file, completion port and pages.
// Only one copy of each job runs, either on its thread or inline on spawn
// failure. The caller joins all workers before accessing any of the pages.
#[derive(Clone, Copy)]
struct Lane(*mut c_void);
unsafe impl Send for Lane {}
struct Pages(*const u8);
unsafe impl Send for Pages {}

impl Lane {
    fn read(self, chunk: &[u32], depth: u32) -> Result<Pages> {
        let begun =
            check(unsafe { spud_pages_begin(self.0, chunk.as_ptr(), chunk.len() as u32, depth) });
        // Always drain, even after a failed submission.
        let mut ptr = ptr::null();
        let ended = check(unsafe { spud_pages_end(self.0, &mut ptr) });
        begun.and(ended).map(|()| Pages(ptr))
    }
}

// A failed spawn never started the job. Run just that lane here, preserving
// page order and joining every successful spawn even if another read failed.
fn run_lanes<'scope, T, F: FnOnce() -> Result<T> + Copy>(
    jobs: impl Iterator<Item = F>,
    mut spawn: impl FnMut(F) -> std::io::Result<std::thread::ScopedJoinHandle<'scope, Result<T>>>,
) -> Vec<Result<T>> {
    let running: Vec<_> = jobs.map(|job| spawn(job).map_err(|_| job())).collect();
    running
        .into_iter()
        .map(|result| match result {
            Ok(lane) => lane
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("PLE lane panicked"))),
            Err(inline) => inline,
        })
        .collect()
}

pub struct Reader {
    pub depth: u32,
    encoding: Encoding,
    line: usize,
    per: usize,
    handle: *mut c_void,
    active: usize,
    batch: usize,
    lanes: Vec<*mut c_void>,
    // A lane owns one overlapped file handle for a complete batch. The
    // dedicated pool keeps blocking reads off the compute pool.
    workers: Option<(u32, Option<rayon::ThreadPool>)>,
    tags: Vec<u32>,
    cache: Vec<u8>,
    decoded: Vec<[f32; 128]>,
    row_tags: Vec<u32>,
    pending: Vec<u32>,
    // Index of each pending page, so large prompt groups stay linear.
    positions: HashMap<u32, usize>,
    rows: [u64; 16],
    embedding: Vec<f32>,
    staging: Vec<f32>,
    pub reads: u64,
    pub wait_ns: u128,
    pub(super) jobs: Option<Vec<ReadJob>>,
}

// SAFETY: PageReads owns a reopened file, completion port and stable VirtualAlloc
// buffers. They have no thread affinity. Transfer exclusive ownership only
// between batches, never a borrowed slice or a pointer into a Rust object.
unsafe impl Send for Reader {}

impl Reader {
    // Keep the original page cache for spatial locality. A second cache
    // retains exactly the requested rows and avoids decoding hits again.
    pub fn expand(&mut self, spare: u64) -> u64 {
        let n = ((spare / 16).min(1024 * 1024 * 1024) as usize / (128 * 4 + 4)) & !1;
        if n < SLOTS
            || self.row_tags.try_reserve_exact(n).is_err()
            || self.decoded.try_reserve_exact(n).is_err()
        {
            return 0;
        }
        self.row_tags.resize(n, u32::MAX);
        self.decoded.resize(n, [0.; 128]);
        (n * (128 * 4 + 4)) as u64
    }

    fn remember(&mut self, rows: &[u64], data: &[f32]) {
        if self.row_tags.is_empty() {
            return;
        }
        for (&row, values) in rows.iter().zip(data.as_chunks::<128>().0) {
            if !touch(&mut self.row_tags, row as u32) {
                let index = install_tag(&mut self.row_tags, row as u32);
                self.decoded[index] = *values;
            }
        }
    }

    pub fn cold(&mut self) {
        self.tags.fill(u32::MAX);
        self.row_tags.fill(u32::MAX);
    }

    // A failed submission or an early HIP error can leave a partial batch.
    // Discard the pages only after all OVERLAPPED writes have completed.
    pub fn drain(&mut self) -> Result<()> {
        let mut ptr = ptr::null();
        check(unsafe { spud_pages_end(self.handle, &mut ptr) })
    }

    pub fn open(pack: &dyn spud_reference::WeightSource) -> Result<Self> {
        Self::open_config(pack, ACTIVE, BATCH)
    }
    fn open_config(
        pack: &dyn spud_reference::WeightSource,
        active: usize,
        batch: usize,
    ) -> Result<Self> {
        ensure!((1..=16).contains(&active) && matches!(batch, 128 | 256));
        let lanes = 2 * active;
        let capacity = slots(active, batch);
        let (_, file) = pack
            .storage()?
            .context("PLE requires a local page source")?;
        let file = file.context("missing PLE file")?;
        let encoding = pack.ple_encoding().context("model has no PLE")?;
        let line = encoding.bytes(&[128])? as usize;
        let mut reader = Self {
            depth: 16,
            encoding,
            line,
            per: PAGE / line,
            handle: ptr::null_mut(),
            active,
            batch,
            lanes: Vec::with_capacity(lanes - 1),
            workers: None,
            tags: vec![u32::MAX; capacity],
            cache: vec![0; capacity * PAGE],
            decoded: Vec::new(),
            row_tags: Vec::new(),
            pending: Vec::with_capacity(lanes * batch),
            positions: HashMap::with_capacity(lanes * batch),
            rows: [0; 16],
            embedding: vec![0.; 2048],
            staging: Vec::new(),
            reads: 0,
            wait_ns: 0,
            jobs: None,
        };
        check(unsafe { spud_pages_open(file.as_raw_handle(), batch as u32, &mut reader.handle) })?;
        for _ in 1..lanes {
            let mut lane = ptr::null_mut();
            let code = unsafe { spud_pages_open(file.as_raw_handle(), batch as u32, &mut lane) };
            if !lane.is_null() {
                reader.lanes.push(lane);
            }
            check(code)?;
        }
        Ok(reader)
    }

    pub fn begin(&mut self, rows: [u64; 16]) -> Result<()> {
        ensure!(rows.iter().all(|r| *r < ROWS), "invalid PLE row");
        self.rows = rows;
        self.pending.clear();
        self.positions.clear();
        for row in rows {
            self.want(row);
        }
        self.reads += self.pending.len() as u64;
        check(unsafe {
            spud_pages_begin(
                self.handle,
                self.pending.as_ptr(),
                self.pending.len() as u32,
                self.depth,
            )
        })
    }

    pub fn finish(&mut self) -> Result<&[f32]> {
        let start = Instant::now();
        let mut ptr = ptr::null();
        check(unsafe { spud_pages_end(self.handle, &mut ptr) })?;
        self.wait_ns += start.elapsed().as_nanos();
        // Pages remain valid until the next begin. Resolve all hits before
        // replacing any colliding slots, including collisions within this batch.
        let pages = unsafe { std::slice::from_raw_parts(ptr, self.pending.len() * PAGE) };
        let mut embedding = std::mem::take(&mut self.embedding);
        let decoded = self.decode(&self.rows, &[pages], &mut embedding);
        if decoded.is_ok() {
            let rows = self.rows;
            self.remember(&rows, &embedding);
        }
        self.embedding = embedding;
        decoded?;
        self.install(&[pages]);
        Ok(&self.embedding)
    }

    /// Read the rows of many tokens, `out[2048 * t..]` for token `t`, with
    /// two banks of independent readers. The values equal `begin`
    /// and `finish` for each token. Lane time counts as wait. Stops early, leaving the rest of `out` unchanged,
    /// when `more` returns false.
    pub fn read_rows(
        &mut self,
        rows: &[Rows],
        out: &mut [f32],
        mut more: impl FnMut() -> Result<bool>,
    ) -> Result<()> {
        ensure!(out.len() == rows.len() * 2048, "PLE output size");
        ensure!(rows.iter().flatten().all(|r| *r < ROWS), "invalid PLE row");
        ensure!((1..=64).contains(&self.depth), "invalid PLE queue depth");
        let bank = self.active.min(self.depth as usize) * self.batch;
        let capacity = bank * 2;
        let mut start = 0;
        while start < rows.len() {
            if !more()? {
                return Ok(());
            }
            self.pending.clear();
            self.positions.clear();
            let mut end = start;
            while end < rows.len() {
                let before = self.pending.len();
                for &row in &rows[end] {
                    self.want(row);
                }
                if self.pending.len() > capacity {
                    for p in self.pending.drain(before..) {
                        self.positions.remove(&p);
                    }
                    break;
                }
                end += 1;
            }
            self.reads += self.pending.len() as u64;
            if (self.pending.len() > self.batch || rows.len() >= 8)
                && self.workers.as_ref().is_none_or(|(d, _)| *d != self.depth)
            {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(self.active.min(self.depth as usize) + 2)
                    .thread_name(|i| format!("spud-ple-{i}"))
                    .build()
                    .ok();
                self.workers = Some((self.depth, pool));
            }
            let pool = self.workers.as_ref().and_then(|(_, p)| p.as_ref());
            let mut lanes = std::iter::once(self.handle)
                .chain(self.lanes.iter().copied())
                .map(Lane)
                .collect::<Vec<_>>();
            let depth = self.depth;
            let batch = self.batch;
            let (front, back) = self.pending.split_at(bank.min(self.pending.len()));
            let wait = Instant::now();
            let (a, b) = lanes.split_at_mut(self.active);
            let mut pages = read_bank(a, front, depth, batch, pool)?;
            self.wait_ns += wait.elapsed().as_nanos();
            let flat = rows[start..end].as_flattened();
            let data = &mut out[start * 2048..end * 2048];
            if back.is_empty() {
                self.decode(flat, &pages, data)?;
            } else {
                // Positions refer to the combined immutable bank order. No
                // tag is evicted until both decoders have finished.
                let cut = flat
                    .iter()
                    .take_while(|&&row| {
                        let key = (row as usize / self.per) as u32;
                        self.positions.get(&key).is_none_or(|&i| i < bank)
                    })
                    .count();
                let (head, tail) = data.split_at_mut(cut * 128);
                let decoder = self.decoder();
                let read = move || {
                    let b = b;
                    let wait = Instant::now();
                    let result = read_bank(b, back, depth, batch, pool);
                    (result, wait.elapsed().as_nanos())
                };
                let mut decode = || decoder.decode_impl(&flat[..cut], &pages, head, pool.is_some());
                let ((next, ns), decoded) = if let Some(pool) = pool {
                    pool.install(move || rayon::join(read, decode))
                } else {
                    (read(), decode())
                };
                self.wait_ns += ns;
                decoded?;
                pages.extend(next?);
                self.decode(&flat[cut..], &pages, tail)?;
            }
            self.remember(flat, &out[start * 2048..end * 2048]);
            self.install(&pages);
            start = end;
        }
        Ok(())
    }

    // Queue the page holding `row` unless it is cached or already queued.
    fn want(&mut self, row: u64) {
        let p = (row as usize / self.per) as u32;
        if (self.row_tags.is_empty() || !touch(&mut self.row_tags, row as u32))
            && !touch(&mut self.tags, p)
            && !self.positions.contains_key(&p)
        {
            self.positions.insert(p, self.pending.len());
            self.pending.push(p);
        }
    }

    // Resolve every row before `install` replaces any colliding slot,
    // including collisions within this batch.

    fn decoder(&self) -> Decoder<'_> {
        Decoder {
            batch: self.batch,
            tags: &self.tags,
            cache: &self.cache,
            row_tags: &self.row_tags,
            decoded: &self.decoded,
            positions: &self.positions,
            encoding: self.encoding,
            line: self.line,
            per: self.per,
        }
    }

    fn decode(&self, rows: &[u64], pages: &[&[u8]], out: &mut [f32]) -> Result<()> {
        let decoder = self.decoder();
        if rows.len() >= 128
            && let Some((_, Some(pool))) = &self.workers
        {
            return pool.install(|| decoder.decode(rows, pages, out));
        }
        decoder.decode_serial(rows, pages, out)
    }

    fn install(&mut self, pages: &[&[u8]]) {
        let all = pages.iter().flat_map(|batch| batch.as_chunks::<PAGE>().0);
        for (&p, src) in self.pending.iter().zip(all) {
            let slot = install_tag(&mut self.tags, p);
            self.cache[slot * PAGE..(slot + 1) * PAGE].copy_from_slice(src);
        }
    }
}

// SAFETY: the caller gives each bank distinct native handles and consumes
// all slices before reusing the corresponding handles.
fn read_bank<'a>(
    lanes: &'a mut [Lane],
    indices: &[u32],
    depth: u32,
    batch: usize,
    pool: Option<&rayon::ThreadPool>,
) -> Result<Vec<&'a [u8]>> {
    let jobs = lanes
        .iter()
        .copied()
        .zip(indices.chunks(batch))
        .zip(lane_depths(depth, indices.len(), batch))
        .map(|((lane, chunk), d)| move || lane.read(chunk, d));
    let done: Vec<Result<Pages>> = if indices.len() <= batch {
        jobs.map(|job| job()).collect()
    } else if let Some(pool) = pool {
        use rayon::prelude::*;
        let jobs: Vec<_> = jobs.collect();
        pool.install(move || jobs.into_par_iter().map(|job| job()).collect())
    } else {
        std::thread::scope(|scope| {
            run_lanes(jobs, |job| {
                std::thread::Builder::new().spawn_scoped(scope, job)
            })
        })
    };
    done.into_iter()
        .zip(indices.chunks(batch))
        .map(|(p, chunk)| Ok(unsafe { std::slice::from_raw_parts(p?.0, chunk.len() * PAGE) }))
        .collect()
}

impl Drop for Reader {
    fn drop(&mut self) {
        for &lane in std::iter::once(&self.handle).chain(&self.lanes) {
            unsafe { spud_pages_close(lane) }
        }
    }
}

#[cfg(test)]
mod tests;
