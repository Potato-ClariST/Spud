//! Qwen4 target KV only. The draft and the FP32 index stay resident.
//! The mapped suffix is authoritative. CLOCK copies are disposable.
use super::*;
use crate::plan::basin::{CTX, HOT, LOCAL, ROW, STATE};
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
    start + n > HOT && (start < HOT || n > 3)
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
        if start < HOT || n > 3 {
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
