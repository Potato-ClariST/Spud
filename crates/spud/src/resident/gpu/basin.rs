//! Qwen4 target KV only. The draft and the FP32 index stay resident.
//! The mapped suffix is authoritative. CLOCK copies are disposable.
use super::*;
use crate::plan::basin::{CTX, HOT, LOCAL, ROW, STATE, WIDTH};
use std::cell::Cell;

struct Layer {
    host: Pinned,
    mapped: Span,
    state: Span,
    next: Cell<usize>,
    epoch: Cell<u32>,
}
pub(in crate::resident) struct Basin {
    layers: Vec<Layer>,
    stage: Span,
    stream: Handle,
    fence: Handle,
    ready: Handle,
    reads: Cell<usize>,
}

fn staged(start: usize, n: usize) -> bool {
    start + n > HOT && (start < HOT || n > WIDTH)
}

impl Basin {
    pub(in crate::resident) fn new(g: &mut Gpu, ctx: usize) -> Result<Self> {
        ensure!((LOCAL..=CTX).contains(&ctx));
        let mut b = Self {
            layers: Vec::new(),
            stage: g.alloc(ctx * ROW)?,
            stream: null_mut(),
            fence: null_mut(),
            ready: null_mut(),
            reads: Cell::new(0),
        };
        unsafe {
            check(hipStreamCreateWithFlags(&mut b.stream, 1))?;
            check(hipEventCreateWithFlags(&mut b.fence, 2))?;
            check(hipEventCreateWithFlags(&mut b.ready, 2))?;
        }
        for _ in 0..10 {
            let (host, mapped) = Exchange::map((ctx - HOT) * ROW / 4)?;
            let state = g.alloc(STATE)?;
            state.clear()?;
            b.layers.push(Layer {
                host,
                mapped,
                state,
                next: Cell::new(0),
                epoch: Cell::new(0),
            });
        }
        eprintln!(
            "BasinKV enabled: {} GPU bytes, {} pinned bytes",
            crate::plan::basin::gpu(ctx as u64),
            crate::plan::basin::host(ctx as u64)
        );
        Ok(b)
    }
    #[cfg(feature = "matrix-trial")]
    pub(in crate::resident) fn idle_stage(&self, pos: usize) -> Option<Span> {
        // Once past HOT, every ordinary decode window fits in the sparse path.
        // Forward recalls the loan before the next staged access.
        (pos >= HOT).then_some(self.stage)
    }

    #[cfg(feature = "matrix-trial")]
    pub(in crate::resident) fn needs_stage(&self, pos: usize, n: usize) -> bool {
        staged(pos, n)
    }

    // Queue the next layer at the start of the preceding delta blocks.
    pub(in crate::resident) fn prefetch(
        &self,
        i: usize,
        local: Span,
        start: usize,
        n: usize,
    ) -> Result<()> {
        if !staged(start, n) {
            return Ok(());
        }
        ensure!(start + n <= self.stage.size() / ROW && local.size() == LOCAL * ROW);
        let hot = start.min(HOT) * ROW;
        let cold = start * ROW - hot;
        unsafe {
            check(hipEventRecord(self.fence, null_mut()))?;
            check(hipStreamWaitEvent(self.stream, self.fence, 0))?;
            if hot > 0 {
                check(hipMemcpyAsync(self.stage.0, local.0, hot, 3, self.stream))?;
            }
            if cold > 0 {
                check(hipMemcpyAsync(
                    self.stage.part(hot, cold).0,
                    self.layers[i].host.0,
                    cold,
                    1,
                    self.stream,
                ))?;
            }
            check(hipEventRecord(self.ready, self.stream))?;
        }
        self.reads.set(self.reads.get() + cold);
        Ok(())
    }
    pub(in crate::resident) fn store(
        &self,
        g: &Gpu,
        i: usize,
        local: Span,
        kv: Span,
        start: usize,
        n: usize,
    ) -> Result<Span> {
        let h = &self.layers[i];
        ensure!(
            start + n <= self.stage.size() / ROW
                && g.quant.is_some()
                && local.size() == LOCAL * ROW
        );
        use crate::resident::attention::store_q8;
        if start + n <= HOT {
            h.next.set(0);
            store_q8(g, kv, local, start, n)?;
            return Ok(local);
        }
        if !staged(start, n) {
            store_q8(g, kv, h.mapped, start - HOT, n)?;
            return Ok(local);
        }
        h.next.set(0);
        check(unsafe { hipStreamWaitEvent(null_mut(), self.ready, 0) })?;
        store_q8(g, kv, self.stage, start, n)?;
        if start < HOT {
            let bytes = (HOT - start) * ROW;
            local
                .part(start * ROW, bytes)
                .copy_from(self.stage.part(start * ROW, bytes))?;
        }
        let split = start.max(HOT);
        let len = (start + n - split) * ROW;
        unsafe {
            check(hipMemcpyAsync(
                h.host.0.wrapping_byte_add((split - HOT) * ROW),
                self.stage.part(split * ROW, len).0,
                len,
                2,
                null_mut(),
            ))?;
        }
        Ok(self.stage)
    }
    pub(in crate::resident) fn remap(
        &self,
        g: &Gpu,
        i: usize,
        local: Span,
        ids: Span,
        start: usize,
        n: usize,
    ) -> Result<bool> {
        if start < HOT || n > WIDTH {
            return Ok(false);
        }
        ensure!(
            n > 0
                && start + n <= self.stage.size() / ROW
                && ids.size() >= n * 2052 * 4
                && local.size() == LOCAL * ROW
        );
        let h = &self.layers[i];
        let mut prev = h.next.get();
        let mut ep = h.epoch.get().wrapping_add(1);
        // Arbitrary checkpoint restore and prefill invalidate ownership.
        // A short verification rollback only dirties the affected groups.
        if prev < start || prev > start + 3 || ep == 0 {
            launch!(g, c"basin_reset", (CTX - HOT).div_ceil(1024), 256, h.state);
            prev = start;
            ep = 1;
        }
        h.epoch.set(ep);
        h.next.set(0);
        launch!(
            g,
            c"basin_plan",
            1,
            512,
            h.state,
            ids,
            start as u32,
            n as u32,
            prev as u32,
            ep
        );
        launch!(
            g,
            c"basin_fill",
            n * 513,
            128,
            h.state,
            h.mapped,
            local,
            start as u32,
            n as u32
        );
        h.next.set(start + n);
        Ok(true)
    }
    fn report(&self) -> Result<()> {
        let mut sums = [0u64; 6];
        for h in &self.layers {
            let mut words = [0u32; 6];
            h.state.read(&mut words)?;
            for (sum, x) in sums.iter_mut().zip(words) {
                *sum += x as u64;
            }
        }
        let [hits, misses, prefix, tail, _, rewrites] = sums;
        eprintln!(
            "BasinKV stats hits={hits} misses={misses} prefix={prefix} tail={tail} invalidated={rewrites} decode_bytes={} prefill_bytes={}",
            (4 * misses + tail) * ROW as u64,
            self.reads.get()
        );
        Ok(())
    }
    pub(in crate::resident) fn statistics(&self) {
        let _ = self.report();
    }
}
impl Drop for Basin {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                hipDeviceSynchronize();
                hipStreamDestroy(self.stream);
            }
            if !self.fence.is_null() {
                hipEventDestroy(self.fence);
            }
            if !self.ready.is_null() {
                hipEventDestroy(self.ready);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_boundary() {
        assert!(!staged(HOT - WIDTH, WIDTH));
        assert!(staged(HOT - 1, WIDTH));
        assert!(!staged(HOT, WIDTH));
        assert!(staged(HOT, WIDTH + 1));
        assert!(!staged(CTX - WIDTH, WIDTH));
        assert_eq!(LOCAL - HOT, 4 * (2048 + WIDTH));
    }

    #[cfg(feature = "basin-four")]
    #[test]
    #[ignore = "native gfx1201, four full disjoint selector rows and rollback"]
    fn basin_four_rewind() -> Result<()> {
        let mut g = Gpu::open()?;
        let mut basin = Basin::new(&mut g, 65536)?;
        #[cfg(feature = "matrix-trial")]
        let marker = {
            ensure!(basin.idle_stage(HOT - 1).is_none());
            ensure!(basin.needs_stage(HOT - 1, WIDTH));
            ensure!(basin.needs_stage(HOT, WIDTH + 1));
            ensure!(!basin.needs_stage(HOT, WIDTH));
            let marker = basin.idle_stage(HOT).unwrap().part(0, 64);
            marker.upload(&[0x5au8; 64])?;
            marker
        };
        let local = g.alloc(LOCAL * ROW)?;
        let ids = g.alloc(4 * 2052 * 4)?;
        let mut shadow = vec![0u8; LOCAL * ROW];
        let mut source = vec![0u8; 9000 * ROW];
        for (i, b) in source.chunks_exact_mut(4).enumerate() {
            b.copy_from_slice(&(i as u32).to_le_bytes());
        }
        basin.layers[0].host.bytes()[..source.len()].copy_from_slice(&source);
        // Window one pins all 2048 slots. Each subsequent window revises
        // the last rejected rows, with every possible tail length.
        let mut prev = 0;
        for turn in 0..9 {
            let start = HOT + 8192 + turn;
            if turn > 0 {
                let a = (start - HOT) * ROW;
                let b = (prev - HOT) * ROW;
                source[a..b].fill(turn as u8);
                basin.layers[0].host.bytes()[a..b].copy_from_slice(&source[a..b]);
            }
            let mut indices = vec![0u32; 4 * 2052];
            for q in 0..4 {
                let end = start + q + 1;
                let first = HOT + 2048 * q + (end / 4 * 4 - HOT - 8192);
                for j in 0..2048 {
                    indices[q * 2052 + j] = (first + j) as u32;
                }
                for j in 0..end % 4 {
                    indices[q * 2052 + 2048 + j] = (end / 4 * 4 + j) as u32;
                }
            }
            ids.upload(&indices)?;
            ensure!(basin.remap(&g, 0, local, ids, start, 4)?);
            let mut physical = vec![0u32; indices.len()];
            ids.read(&mut physical)?;
            local.read(&mut shadow)?;
            for q in 0..4 {
                ensure!(physical[q * 2052 + 2051] == 0);
                for j in 0..2048 + (start + q + 1) % 4 {
                    let pos = q * 2052 + j;
                    let dst = physical[pos] as usize;
                    ensure!((HOT..LOCAL).contains(&dst));
                    let src = (indices[pos] as usize - HOT) * ROW;
                    ensure!(
                        shadow[dst * ROW..(dst + 1) * ROW] == source[src..src + ROW],
                        "bad remap {turn} {q} {j}"
                    );
                }
            }
            prev = start + 4;
        }
        #[cfg(feature = "matrix-trial")]
        {
            let mut bytes = [0u8; 64];
            marker.read(&mut bytes)?;
            ensure!(bytes == [0x5a; 64]);
        }
        let mut counts = [0u32; 6];
        basin.layers[0].state.read(&mut counts)?;
        ensure!(counts[0] > 0 && counts[1] >= 2048 && counts[5] > 0);
        Ok(())
    }
}
