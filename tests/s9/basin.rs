// Isolated 262144-token Q8/Q8 comparison. The GPU prefix and mapped suffix
// are authoritative up to the cursor. All other copies are disposable.
use crate::plan::{HOT, LOCAL_KV, META};
use std::cell::Cell;
const ROW: usize = 1088;
struct History {
    host: Pinned,
    mapped: Span,
    pages: Span,
    next: Cell<usize>,
}
pub(super) struct Basin {
    rows: Vec<History>,
    stage: Span,
    stream: Handle,
    used: Handle,
    ahead: bool,
    reuse: bool,
    reads: Cell<usize>,
    writes: Cell<usize>,
    copies: Cell<usize>,
    wait: Cell<u64>,
    joins: Cell<usize>,
}

impl Basin {
    pub fn new(g: &mut Gpu, ctx: usize, count: usize) -> Result<Self> {
        ensure!(ctx == 262144);
        let mut b = Self {
            rows: vec![],
            stage: g.alloc(ctx * ROW)?,
            stream: null_mut(),
            used: null_mut(),
            ahead: std::env::var_os("SPUD_NO_PREFETCH").is_none(),
            reuse: std::env::var_os("SPUD_NO_REUSE").is_none(),
            reads: Cell::new(0),
            writes: Cell::new(0),
            copies: Cell::new(0),
            wait: Cell::new(0),
            joins: Cell::new(0),
        };
        unsafe {
            check(hipStreamCreateWithFlags(&mut b.stream, 1))?;
            check(hipEventCreateWithFlags(&mut b.used, 2))?;
        }
        for _ in 0..count {
            let (host, mapped) = Exchange::map((ctx - HOT) * ROW / 4)?;
            let pages = g.alloc(META)?;
            pages.clear()?;
            b.rows.push(History {
                host,
                mapped,
                pages,
                next: Cell::new(0),
            });
        }
        Ok(b)
    }
    pub fn invalidate(&self) {
        for h in &self.rows {
            h.next.set(0);
        }
    }
    // The previous layer's last stage reader and any write-through must
    // finish before the copy stream may overwrite the shared layer.
    pub fn prefetch(
        &self,
        index: usize,
        local: Span,
        start: usize,
        n: usize,
        ahead: bool,
    ) -> Result<()> {
        if start + n <= HOT || n == 1 || self.ahead != ahead {
            return Ok(());
        }
        let h = &self.rows[index];
        let warm = start.min(HOT) * ROW;
        let cold = start * ROW - warm;
        ensure!(local.size() == LOCAL_KV * ROW && start * ROW <= self.stage.size());
        unsafe {
            check(hipEventRecord(self.used, null_mut()))?;
            check(hipStreamWaitEvent(self.stream, self.used, 0))?;
            if warm > 0 {
                check(hipMemcpyAsync(self.stage.0, local.0, warm, 3, self.stream))?;
            }
            if cold > 0 {
                check(hipMemcpyAsync(
                    self.stage.part(warm, cold).0,
                    h.host.0,
                    cold,
                    1,
                    self.stream,
                ))?;
            }
        }
        self.reads.set(self.reads.get() + cold);
        self.copies.set(self.copies.get() + warm);
        Ok(())
    }
    pub fn target(&self, index: usize, local: Span, start: usize, n: usize) -> Result<(Span, u32)> {
        let h = &self.rows[index];
        if start + n <= HOT {
            h.next.set(0);
            return Ok((local, start as u32));
        }
        if n == 1 {
            self.writes.set(self.writes.get() + ROW);
            return Ok((h.mapped, (start - HOT) as u32));
        }
        h.next.set(0);
        self.prefetch(index, local, start, n, false)?;
        let t = Instant::now();
        check(unsafe { hipStreamSynchronize(self.stream) })?;
        self.wait
            .set(self.wait.get() + t.elapsed().as_nanos() as u64);
        self.joins.set(self.joins.get() + 1);
        Ok((self.stage, start as u32))
    }
    pub fn save(&self, index: usize, local: Span, start: usize, n: usize) -> Result<()> {
        if n == 1 || start + n <= HOT {
            return Ok(());
        }
        let split = start.max(HOT);
        let bytes = (start + n - split) * ROW;
        let h = &self.rows[index];
        unsafe {
            if start < HOT {
                let part = (HOT - start) * ROW;
                check(hipMemcpyAsync(
                    local.part(start * ROW, part).0,
                    self.stage.part(start * ROW, part).0,
                    part,
                    3,
                    null_mut(),
                ))?;
            }
            check(hipMemcpyAsync(
                h.host.0.wrapping_byte_add((split - HOT) * ROW),
                self.stage.part(split * ROW, bytes).0,
                bytes,
                2,
                null_mut(),
            ))?;
        }
        self.writes.set(self.writes.get() + bytes);
        Ok(())
    }
    pub fn gather(
        &self,
        g: &Gpu,
        index: usize,
        local: Span,
        ids: Span,
        start: usize,
    ) -> Result<()> {
        let h = &self.rows[index];
        if h.next.get() != start || !self.reuse {
            g.launch(
                c"basin_reset",
                (262144 - HOT).div_ceil(1024),
                256,
                &mut [h.pages.into()],
            )?;
        }
        let end = (start + 1) as u64;
        g.launch(
            c"basin_plan",
            1,
            512,
            &mut [h.pages.into(), ids.into(), end],
        )?;
        g.launch(
            c"basin_fill",
            513,
            128,
            &mut [h.pages.into(), h.mapped.into(), local.into(), end],
        )?;
        h.next.set(start + 1);
        Ok(())
    }
    pub fn report(&self) -> Result<serde_json::Value> {
        let mut total = [0u64; 4];
        for h in &self.rows {
            let mut x = [0u32; 4];
            h.pages.read(&mut x)?;
            for (dst, v) in total.iter_mut().zip(x) {
                *dst += v as u64;
            }
        }
        let [hits, misses, prefix, tail] = total;
        Ok(
            serde_json::json!({"prefetch":self.ahead,"reuse":self.reuse,"hits":hits,"misses":misses,
            "prefix":prefix,"tail":tail,"decode_read":(4*misses+tail)*ROW as u64,"prefill_read":self.reads.get(),
            "d2d":self.copies.get(),"write":self.writes.get(),"join_ns":self.wait.get(),"joins":self.joins.get()}),
        )
    }
}
impl Drop for Basin {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                hipDeviceSynchronize();
                hipStreamDestroy(self.stream);
            }
            if !self.used.is_null() {
                hipEventDestroy(self.used);
            }
        }
    }
}

// Exercise actual GPU CLOCK, mapped misses and remapping against a byte
// oracle, including wraparound and a rewritten group after rollback.
#[cfg(test)]
#[test]
#[ignore = "requires native gfx1201"]
fn device_basin_pages() -> Result<()> {
    let mut g = Gpu::open()?;
    let mut b = Basin::new(&mut g, 262144, 1)?;
    let local = g.alloc(LOCAL_KV * ROW)?;
    let selected = g.alloc(2052 * 4)?;
    let mut ids = [0u32; 2052];
    let mut rows = vec![0u8; LOCAL_KV * ROW];
    let mut x = vec![0u8; 16384 * ROW];
    for (i, word) in x.chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&(i as u32).wrapping_mul(23679131).to_le_bytes());
    }
    local.clear()?;
    let begin = HOT - 2;
    b.prefetch(0, local, begin, 4096, true)?;
    let (stage, pos) = b.target(0, local, begin, 4096)?;
    stage
        .part(pos as usize * ROW, 4096 * ROW)
        .upload(&x[..4096 * ROW])?;
    b.save(0, local, begin, 4096)?;
    for j in 1..4 {
        let start = begin + j * 4096;
        b.prefetch(0, local, start, 4096, true)?;
        let (stage, pos) = b.target(0, local, start, 4096)?;
        let mut prev = vec![0u8; j * 4096 * ROW];
        stage.part(begin * ROW, prev.len()).read(&mut prev)?;
        assert!(prev == x[..prev.len()]);
        stage
            .part(pos as usize * ROW, 4096 * ROW)
            .upload(&x[j * 4096 * ROW..(j + 1) * 4096 * ROW])?;
        b.save(0, local, start, 4096)?;
    }
    g.sync()?;
    for step in 0..22 {
        let base = if step < 20 { step / 2 % 7 * 512 } else { 0 };
        let start = HOT + 15000 + step;
        // Simulate rewriting a stale branch before reading the same IDs.
        if step == 20 {
            b.invalidate();
            x[2 * ROW..6 * ROW].fill(123);
            b.rows[0].host.bytes()[..4 * ROW].fill(123);
        }
        let mut expect = vec![];
        for (i, id) in ids[..2048].iter_mut().enumerate() {
            *id = (HOT + base * 4 + i) as u32;
            expect.push(*id as usize);
        }
        for i in 0..(start + 1) % 4 {
            let p = (start + 1) / 4 * 4 + i;
            ids[2048 + i] = p as u32;
            expect.push(p);
        }
        selected.upload(&ids)?;
        b.gather(&g, 0, local, selected, start)?;
        selected.read(&mut ids)?;
        assert_eq!(ids[2051], 0);
        local.read(&mut rows)?;
        for (&id, logical) in ids.iter().zip(expect) {
            let physical = id as usize * ROW;
            let src = (logical - begin) * ROW;
            assert!(
                rows[physical..physical + ROW] == x[src..src + ROW],
                "{step} {logical} {id}"
            );
        }
    }
    let report = b.report()?;
    eprintln!("{report}");
    assert_eq!(report["hits"], if b.reuse { 11 * 512 } else { 0 });
    Ok(())
}
