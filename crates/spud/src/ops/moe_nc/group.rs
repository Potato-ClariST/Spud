use super::*;
use crate::resident::weights::quant::{HALF_ROWS, bytes16, pack16};
/// Slots of one expert that share a read of its weights, see `p16_run_up`.
const RUN: usize = 256;
/// Hidden rows in flight. Longer slot lists go through in several launches.
const HIDDEN: usize = crate::plan::nemochonk::HIDDEN;
/// Bytes of the job list for any prompt tile.
pub fn job_bytes(experts: usize, slots: usize) -> usize {
    (experts + slots.div_ceil(RUN)) * 24
}
impl Executor<'_> {
    /// Whether a prompt tile multiplies FP16 rows on the matrix units.
    fn half(&self, g: &Gpu, rows: usize, work: &Work) -> bool {
        let slots = rows * self.top;
        g.policy.prompt16
            && !work.verify
            && rows >= HALF_ROWS
            && crate::plan::nemochonk::half_experts(self.lat, self.inter)
            && work.x_q8.size() >= bytes16(rows, self.lat)
            && work.inter_q8.size() >= bytes16(slots.min(HIDDEN), self.inter)
            && work.slots.size() >= job_bytes(self.table.up_host.len(), slots) + slots * 4
    }

    /// `launch_pair_group` with FP16 rows. Listed jobs hold at most `RUN` slots.
    #[allow(clippy::too_many_arguments)]
    fn launch_pair_runs(
        &self,
        g: &Gpu,
        (up, down): (Span, Span),
        (jobs, base): (usize, usize),
        slots: Span,
        direct: usize,
        work: &Work,
        rows: usize,
    ) -> Result<()> {
        let runs = if direct > 0 {
            direct.div_ceil(RUN)
        } else {
            jobs
        };
        let room = (rows * self.top).min(HIDDEN);
        ensure!(direct <= room);
        grid!(
            g,
            self.table.kernels.half[0],
            self.inter.div_ceil(64),
            runs,
            128,
            up,
            work.x_q8,
            slots,
            work.inter_q8,
            self.lat as u32,
            self.inter as u32,
            self.top as u32,
            rows as u32,
            room as u32,
            base as u32,
            direct as u32,
            self.clamp.to_bits()
        );
        grid!(
            g,
            self.table.kernels.half[1],
            self.lat.div_ceil(16),
            runs,
            128,
            down,
            work.inter_q8,
            slots,
            work.branches,
            self.inter as u32,
            self.lat as u32,
            room as u32,
            base as u32,
            direct as u32
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_pair_group(
        &self,
        g: &Gpu,
        pair: (Span, Span),
        jobs: usize,
        sl: Span,
        cnt: usize,
        work: &Work,
    ) -> Result<()> {
        ensure!(
            self.top > 0
                && self.lat > 0
                && self.inter > 0
                && self.lat.is_multiple_of(32)
                && self.inter.is_multiple_of(32),
            "bad MXFP4 tile"
        );
        grid!(
            g,
            self.table.kernels.grouped[0],
            self.inter / 32,
            jobs,
            self.table.kernels.up_threads,
            pair.0,
            work.x_q8,
            sl,
            work.inter_q8,
            self.lat as u32,
            self.inter as u32,
            self.top as u32,
            cnt as u32,
            self.clamp.to_bits(),
            u32::from(!work.verify)
        );
        grid!(
            g,
            self.table.kernels.grouped[1],
            self.lat.div_ceil(4),
            jobs,
            128,
            pair.1,
            work.inter_q8,
            sl,
            work.branches,
            self.inter as u32,
            self.lat as u32,
            cnt as u32
        );
        Ok(())
    }

    /// Grouped multi-row prefill: every active expert matrix is loaded/staged once per tile.
    /// Pageable experts overlap DMA transfers via 1-in-flight double-buffered pinned Transfer slots.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_grouped(
        &self,
        g: &Gpu,
        x: Span,
        out: Span,
        rows: usize,
        work: &Work,
        stage: Option<&mut [Transfer; 2]>,
        stats: &mut TrafficStats,
    ) -> Result<()> {
        let t = self.table;
        if rows == 1 {
            return self.decode_one(g, x, out, work, stage, stats);
        }
        t.check_cache()?;
        let n_exp = t.up_host.len();
        let total_slots = rows * self.top;
        let half = self.half(g, rows, work);
        ensure!(
            (half
                || work.x_q8.size() >= rows * (self.lat / 32) * 36
                    && work.inter_q8.size() >= total_slots * (self.inter / 32) * 36)
                && work.branches.size() >= total_slots * self.lat * 4
                && work.slots.size() >= total_slots * 4
                && out.size() >= rows * self.lat * 4
        );
        if work.recorded {
            ensure!(work.verify && rows <= 5 && t.direct() && total_slots <= n_exp);
            linear::blocks(
                g,
                x,
                self.lat,
                self.lat,
                rows,
                t.kernels.input_layout,
                None,
                work.x_q8,
            )?;
            let jobs = work.slots.part(0, total_slots * 24);
            let slots = work.slots.part(total_slots * 24, total_slots * 4);
            launch!(
                g,
                c"nc_verify_jobs",
                1,
                128,
                work.ids,
                t.up_ptrs,
                t.down_ptrs,
                jobs,
                slots,
                total_slots as u32
            );
            self.launch_pair_group(g, (jobs, jobs), total_slots, slots, 0, work)?;
            return self.mix(g, work, rows, out);
        }
        let mut mailbox = work.mailbox.borrow_mut();
        mailbox.publish(work.ids, work.weights, total_slots)?;
        if half {
            pack16(g, x, self.lat, self.lat, rows, work.x_q8)?;
        } else {
            linear::blocks(
                g,
                x,
                self.lat,
                self.lat,
                rows,
                t.kernels.input_layout,
                None,
                work.x_q8,
            )?;
        }
        let raw_ids = mailbox.receive(total_slots)?;
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
        for (slot, pair) in raw_ids.as_chunks::<2>().0.iter().enumerate() {
            let id = u16::from_le_bytes(*pair) as usize;
            ensure!(id < n_exp, "route id out of bounds");
            buckets[id].push(slot as u32);
        }
        let mut flat = Vec::with_capacity(total_slots);
        let mut groups = Vec::new();
        for (id, list) in buckets.into_iter().enumerate() {
            if !list.is_empty() {
                let off = flat.len();
                let cnt = list.len();
                flat.extend(list);
                groups.push((id, off, cnt));
            }
        }
        let split = if half {
            job_bytes(n_exp, total_slots)
        } else {
            n_exp * 24
        };
        ensure!(work.slots.size() >= split + flat.len() * 4);
        let slots = work.slots.part(split, flat.len() * 4);
        slots.upload(&flat)?;
        let mut jobs = Vec::with_capacity(n_exp * 3);
        let mut pages = Vec::new();
        let copy_mapped = stage.is_some()
            && !self.mapped.is_empty()
            && groups
                .iter()
                .filter(|&&(id, _, _)| t.up_host[id] != 0 && !t.resident(id))
                .take(3)
                .count()
                <= 2;
        for (id, off, cnt) in groups {
            if !work.verify
                && let Some(cache) = &t.cache
            {
                cache.hit(id, cnt);
            }
            if t.up_host[id] != 0 {
                if t.resident(id) {
                    stats.vram_hits += cnt as u64;
                } else {
                    stats.mapped_hits += cnt as u64;
                    stats.mapped_bytes += (t.up_bytes + t.down_bytes) as u64;
                    if copy_mapped {
                        stats.staged_bytes += (t.up_bytes + t.down_bytes) as u64;
                        pages.push((id, off, cnt));
                        continue;
                    }
                }
                let (up, down) = t.span_of(id);
                for at in (0..cnt).step_by(if half { RUN } else { cnt }) {
                    let len = if half { RUN.min(cnt - at) } else { cnt };
                    jobs.extend([
                        u64::from(up),
                        u64::from(down),
                        (off + at) as u64 | ((len as u64) << 32),
                    ]);
                }
            } else {
                stats.pageable_hits += cnt as u64;
                stats.pageable_bytes += (t.up_bytes + t.down_bytes) as u64;
                pages.push((id, off, cnt));
            }
        }
        let mut stage = stage;
        let mut pending = [None, None];
        for (i, &(id, _, _)) in pages.iter().take(2).enumerate() {
            pending[i] =
                Some(self.enqueue_miss(&mut stage.as_mut().context("missing staging")?[i], id)?);
        }
        if !jobs.is_empty() {
            let list = work.slots.part(0, jobs.len() * 8);
            list.upload(&jobs)?;
            if half {
                // Consecutive runs whose slots fit the hidden rows.
                let mut from = 0;
                while from < jobs.len() / 3 {
                    let start = jobs[from * 3 + 2] as u32 as usize;
                    let fits = |job: &[u64]| {
                        let (at, len) = (job[2] as u32 as usize, (job[2] >> 32) as usize);
                        at + len - start <= HIDDEN
                    };
                    let n = jobs[from * 3..].chunks(3).take_while(|j| fits(j)).count();
                    let part = list.part(from * 24, n * 24);
                    self.launch_pair_runs(g, (part, part), (n, start), slots, 0, work, rows)?;
                    from += n;
                }
            } else {
                self.launch_pair_group(g, (list, list), jobs.len() / 3, slots, 0, work)?;
            }
        }
        for (i, &(_, off, cnt)) in pages.iter().enumerate() {
            let ring = &mut stage.as_mut().context("missing staging")?[i % 2];
            ring.consume(
                pending[i % 2].take().context("missing page")?,
                None,
                |dev| {
                    let pair = (dev.part(0, t.up_bytes), dev.part(t.up_bytes, t.down_bytes));
                    let slots = slots.part(off * 4, cnt * 4);
                    if half {
                        self.launch_pair_runs(g, pair, (1, 0), slots, cnt, work, rows)
                    } else {
                        self.launch_pair_group(g, pair, 1, slots, cnt, work)
                    }
                },
            )?;
            if let Some(&(id, _, _)) = pages.get(i + 2) {
                pending[i % 2] = Some(self.enqueue_miss(ring, id)?);
            }
        }
        self.mix(g, work, rows, out)
    }
}
