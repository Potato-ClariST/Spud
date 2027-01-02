//! Permanent and borrowed VRAM slots. Every movable ID has exactly one
//! immutable backing pair. A zero backing address means genuine pageable RAM.
use super::*;
use crate::resident::gpu::{CopySource, HostWeights, weight_rows};
use crate::resident::residency::Slots;

pub struct Cache {
    home: Vec<(u64, u64)>,
    slots: Slots,
    device: Vec<(u64, u64)>,
    mapped_start: usize,
    ready: bool,
    #[cfg(feature = "matrix-trial")]
    pub(super) loan: Option<crate::resident::residency::PairLoan>,
    #[cfg(feature = "matrix-trial")]
    pub(super) seed_empty: bool,
}
impl Cache {
    pub fn new(up: &[u64], down: &[u64], vram: usize, slots: usize) -> Option<Self> {
        if slots == 0 {
            return None;
        }
        Some(Self::allocate(up, down, vram, slots))
    }
    fn allocate(up: &[u64], down: &[u64], vram: usize, slots: usize) -> Self {
        let first = vram - slots;
        let n = up.len();
        let mut home: Vec<_> = up.iter().copied().zip(down.iter().copied()).collect();
        let mut device = Vec::with_capacity(n);
        device.extend_from_slice(&home[first..vram]);
        home[first..vram].fill((0, 0));
        Self {
            home,
            device,
            slots: Slots::new(n, first, vram),
            mapped_start: vram,
            ready: true,
            #[cfg(feature = "matrix-trial")]
            loan: None,
            #[cfg(feature = "matrix-trial")]
            seed_empty: false,
        }
    }
    pub fn backing(
        &mut self,
        mapped: &[HostWeights],
        shadow: usize,
        ub: usize,
        db: usize,
    ) -> Result<()> {
        if shadow > 0 {
            ensure!(shadow == self.device.len());
            let u = mapped[0].device().context("missing mapped up shadow")?;
            let d = mapped[1].device().context("missing mapped down shadow")?;
            self.mapped_start = self.slots.first();
            for j in 0..shadow {
                self.home[self.slots.first() + j] =
                    (u.part(j * ub, ub).into(), d.part(j * db, db).into());
            }
        }
        Ok(())
    }
    #[cfg(feature = "matrix-trial")]
    pub fn counts(&self) -> Vec<u32> {
        self.slots.counts()
    }

    // Only the fully mirrored layout has a stable, logical-ID-indexed
    // source for *every* expert. Install the initial permutation before
    // either pointer table is made visible to the device.
    #[cfg(feature = "matrix-trial")]
    pub fn install_order(
        &mut self,
        slots: &[spud_format::ExpertId],
        up: &mut [u64],
        down: &mut [u64],
    ) -> Result<()> {
        ensure!(
            self.slots.first() == 0 && self.mapped_start == 0 && slots.len() == self.home.len()
        );
        ensure!(up.len() == slots.len() && down.len() == slots.len());
        self.slots.recall(0, |_| {});
        for _ in &self.device {
            self.slots.lend();
        }
        for (id, &slot) in slots.iter().enumerate() {
            let index = slot as usize;
            (up[id], down[id]) = self.home[id];
            if index < self.device.len() {
                ensure!(self.slots.replace(id, index).is_none());
                (up[id], down[id]) = self.device[index];
            }
        }
        Ok(())
    }

    pub fn hit(&self, id: usize, count: usize) {
        self.slots.hit(id, count);
    }
    pub fn clear(&mut self) {
        self.slots.clear();
    }
    fn source(&self, id: usize) -> Option<usize> {
        (self.home[id].0 != 0).then(|| id - self.mapped_start)
    }
    fn replace(&mut self, id: usize, victim: usize, up: &mut [u64], down: &mut [u64]) {
        if let Some(old) = self.slots.replace(id, victim) {
            (up[old], down[old]) = self.home[old];
        }
        (up[id], down[id]) = self.device[victim];
    }
}
pub(super) fn pinned(
    ring: &mut Transfer,
    mapped: &[HostWeights],
    i: usize,
    ub: usize,
    db: usize,
) -> Result<Staged> {
    ensure!(mapped.len() >= 2);
    ring.enqueue_sources(&[
        CopySource::weights(&mapped[0], i, 1, ub)?,
        CopySource::weights(&mapped[1], i, 1, db)?,
    ])
}

/// Promotions and missing routes use the same up/down order. Pageable
/// bytes are always gathered into the prepared host buffer before DMA.
pub(super) fn pageable(
    ring: &mut Transfer,
    up: &[u8],
    down: &[u8],
    i: usize,
    ub: usize,
    db: usize,
) -> Result<Staged> {
    let u = weight_rows(up, i, 1, ub)?;
    let d = weight_rows(down, i, 1, db)?;
    let bytes = ub.checked_add(db).context("expert pair size overflow")?;
    let buf = ring
        .prepare()?
        .get_mut(..bytes)
        .context("stream slot overflow")?;
    buf[..ub].copy_from_slice(u);
    buf[ub..].copy_from_slice(d);
    ring.enqueue(bytes)
}
fn install(
    ring: &mut Transfer,
    staged: Staged,
    (u, d): (u64, u64),
    ub: usize,
    db: usize,
) -> Result<()> {
    ring.consume(staged, None, |dev| {
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(u, ub) }.copy_from(dev.part(0, ub))?;
        /* SAFETY: retained expert slab or synthetic range in layout tests. */
        unsafe { Span::from_addr(d, db) }.copy_from(dev.part(ub, db))
    })
}
impl ExpertTable {
    pub(super) fn resident(&self, id: usize) -> bool {
        self.cache
            .as_ref()
            .map_or(id < self.vram, |c| c.slots.resident(id))
    }
    pub fn direct(&self) -> bool {
        self.pageable == 0
            && self
                .cache
                .as_ref()
                .is_none_or(|c| c.slots.first() == c.mapped_start)
    }
    pub fn account(&self, ids: &[u32], stats: &mut TrafficStats) -> Result<()> {
        for (rank, &id) in ids.iter().enumerate() {
            let i = id as usize;
            ensure!(
                i < self.up_host.len(),
                "nonfinite MoE routing weight or invalid route"
            );
            if self.resident(i) {
                stats.vram_hits += 1;
            } else {
                stats.mapped_hits += 1;
                if !ids[..rank].contains(&id) {
                    stats.mapped_bytes += (self.up_bytes + self.down_bytes) as u64;
                }
            }
        }
        Ok(())
    }
    pub(super) fn mapped_index(&self, id: usize) -> Result<usize> {
        if let Some(c) = &self.cache {
            return c.source(id).context("unmapped expert");
        }
        id.checked_sub(self.vram).context("no mapped source")
    }
    pub(super) fn page_index(&self, id: usize) -> usize {
        if id < self.vram {
            self.pageable + id - self.cache.as_ref().unwrap().slots.first()
        } else {
            id - self.vram - self.mapped
        }
    }
    pub(super) fn check_cache(&self) -> Result<()> {
        ensure!(
            self.cache.as_ref().is_none_or(|c| c.ready),
            "incomplete expert remap, reload required"
        );
        Ok(())
    }
    pub fn track(&mut self) {
        self.cache
            .get_or_insert_with(|| Cache::allocate(&self.up_host, &self.down_host, self.vram, 0));
    }
    pub fn lend(&mut self, pair: (Span, Span)) {
        let c = self.cache.as_mut().expect("planned expert loans");
        #[cfg(feature = "matrix-trial")]
        if c.loan.as_mut().is_some_and(|loan| loan.lend(pair)) {
            return;
        }
        c.device.push((pair.0.into(), pair.1.into()));
        c.slots.lend();
    }
    pub fn recall(&mut self) -> Result<()> {
        self.check_cache()?;
        let Some(c) = &mut self.cache else {
            return Ok(());
        };
        let keep = self.vram - c.slots.first();
        #[cfg(feature = "matrix-trial")]
        let restore = c.loan.take().is_some();
        #[cfg(not(feature = "matrix-trial"))]
        let restore = false;
        if !restore && c.device.len() == keep {
            return Ok(());
        }
        c.ready = false;
        c.slots
            .recall(keep, |i| (self.up_host[i], self.down_host[i]) = c.home[i]);
        c.device.truncate(keep);
        self.sync_ptrs()?;
        self.cache.as_mut().unwrap().ready = true;
        Ok(())
    }
    pub fn warm(
        &mut self,
        online_top_k: Option<usize>,
        mut batch: Option<&mut crate::resident::residency::PageBatch<'_>>,
        mapped: &[HostWeights],
        up: &[u8],
        down: &[u8],
        rings: &mut [Transfer; 2],
    ) -> Result<usize> {
        self.check_cache()?;
        let direct = self.direct();
        let Some(c) = &mut self.cache else {
            return Ok(0);
        };
        if c.device.is_empty() {
            return Ok(0);
        }
        c.ready = false;
        let top = if direct { online_top_k } else { None };
        let mut victims = match top {
            #[cfg(feature = "matrix-trial")]
            Some(limit) if c.seed_empty && c.loan.as_ref().is_some_and(|l| l.active()) => {
                c.slots.seed_empty(limit)
            }
            _ => c.slots.victims(top),
        };
        let mut loads = 0;
        let end = c.slots.first() + c.device.len();
        let (ub, db) = (self.up_bytes, self.down_bytes);
        for j in c.slots.first()..end {
            let Some(id) = c.slots.hot_miss(j) else {
                continue;
            };
            let Some(victim) = victims.pop() else {
                break;
            };
            let victim = victim as usize;
            if let Some(b) = &mut batch
                && c.source(id).is_some()
                && ub.is_multiple_of(4096)
                && db.is_multiple_of(4096)
            {
                let (u, d) = c.device[victim];
                let (hu, hd) = c.home[id];
                b.push(hu, u, ub)?;
                b.push(hd, d, db)?;
                c.replace(id, victim, &mut self.up_host, &mut self.down_host);
                loads += 1;
                continue;
            }
            let ring = &mut rings[loads % 2];
            let staged = if let Some(i) = c.source(id) {
                pinned(ring, mapped, i, ub, db)?
            } else {
                let i = if id < self.vram {
                    self.pageable + id - c.slots.first()
                } else {
                    id - self.vram - self.mapped
                };
                pageable(ring, up, down, i, ub, db)?
            };
            install(ring, staged, c.device[victim], ub, db)?;
            c.replace(id, victim, &mut self.up_host, &mut self.down_host);
            loads += 1;
        }
        #[cfg(feature = "matrix-trial")]
        let restore = if let Some(loan) = c.loan.as_ref().filter(|l| l.active()) {
            loan.reset(|id| c.slots.resident(id))?;
            true
        } else {
            false
        };
        #[cfg(not(feature = "matrix-trial"))]
        let restore = false;
        if loads > 0 || restore {
            if let Some(batch) = batch {
                batch.flush()?;
            }
            self.sync_ptrs()?;
        }
        self.cache.as_mut().unwrap().ready = true;
        Ok(loads)
    }

    /// Copy one selected pair and publish both addresses on the same stream.
    pub fn promote(&mut self, g: &Gpu, ids: &[u32], step: u32, frequent: bool) -> Result<bool> {
        self.check_cache()?;
        if !self.direct() {
            return Ok(false);
        }
        let Some(c) = &mut self.cache else {
            return Ok(false);
        };
        // The demand kernel snapshots both backing addresses and residency
        // at warm-up. A host replacement would invalidate that snapshot and
        // may cause eviction to restore a pointer to a different expert.
        #[cfg(feature = "matrix-trial")]
        if c.loan.as_ref().is_some_and(|loan| loan.active()) {
            return Ok(false);
        }
        let choice = if frequent {
            c.slots.frequent(ids, step)
        } else {
            c.slots.promotion(ids, step)
        };
        let Some((id, v, old)) = choice else {
            return Ok(false);
        };
        let (ub, db) = (self.up_bytes, self.down_bytes);
        let (su, sd) = c.home[id];
        let (u, d) = c.device[v];
        ensure!(
            ub.is_multiple_of(16) && db.is_multiple_of(16) && (ub + db) / 16 <= u32::MAX as usize
        );
        ensure!(
            [su, sd, u, d]
                .iter()
                .all(|&p| p != 0 && p.is_multiple_of(16))
        );
        c.ready = false;
        // For an empty slot thread zero writes the final address last.
        let prev = old.unwrap_or(id);
        let (hu, hd) = c.home[prev];
        launch!(
            g,
            c"promote_pair",
            (ub + db).div_ceil(4096),
            256,
            self.up_ptrs,
            self.down_ptrs,
            prev as u32,
            id as u32,
            /* SAFETY: retained expert slab or synthetic range in layout tests. */
            unsafe { Span::from_addr(hu, ub) },
            /* SAFETY: retained expert slab or synthetic range in layout tests. */
            unsafe { Span::from_addr(hd, db) },
            /* SAFETY: retained expert slab or synthetic range in layout tests. */
            unsafe { Span::from_addr(su, ub) },
            /* SAFETY: retained expert slab or synthetic range in layout tests. */
            unsafe { Span::from_addr(sd, db) },
            /* SAFETY: retained expert slab or synthetic range in layout tests. */
            unsafe { Span::from_addr(u, ub) },
            /* SAFETY: retained expert slab or synthetic range in layout tests. */
            unsafe { Span::from_addr(d, db) },
            (ub / 16) as u32,
            (db / 16) as u32
        );
        c.replace(id, v, &mut self.up_host, &mut self.down_host);
        c.ready = true;
        Ok(true)
    }
}
