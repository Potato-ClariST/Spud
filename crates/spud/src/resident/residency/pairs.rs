//! A one- or two-bank Wave32 decode loan for two compressed projections with separate
//! pointer tables. The owning runtime restores both tables before releasing
//! the loan. Never let a CPU replacement policy write the same layer.
use super::{Pool, Span};
use crate::resident::gpu::Gpu;
use anyhow::{Result, ensure};

#[cfg(test)]
mod tests;

const WAYS: usize = 32;
const TABLE: usize = 32 * WAYS;
const JOB: usize = 24;

pub(in crate::resident) struct PairLoan {
    table: Span,
    capacity: usize,
    bases: Vec<u64>,
    sizes: [usize; 2],
    n: usize,
}

impl PairLoan {
    pub fn reserve(pool: &mut Pool, n: usize, sizes: [usize; 2], ways: usize) -> Option<Self> {
        if !(1..=2 * WAYS).contains(&ways)
            || !(1..=u16::MAX as usize).contains(&n)
            || sizes.iter().any(|&s| s == 0 || !s.is_multiple_of(16))
            || sizes[0].checked_add(sizes[1])? > u32::MAX as usize
        {
            return None;
        }
        Some(Self {
            table: pool.take(TABLE * ways.div_ceil(WAYS) + n)?,
            capacity: ways,
            bases: Vec::with_capacity(ways),
            sizes,
            n,
        })
    }

    pub fn lend(&mut self, (up, down): (Span, Span)) -> bool {
        let base = u64::from(up);
        if self.bases.len() >= self.capacity
            || [up.size(), down.size()] != self.sizes
            || !base.is_multiple_of(16)
            || base + up.size() as u64 != u64::from(down)
        {
            return false;
        }
        self.bases.push(base);
        true
    }

    pub fn reset(&self, resident: impl Fn(usize) -> bool) -> Result<()> {
        let bytes = self.metadata();
        let mut data = vec![0u8; bytes + self.n];
        for (row, base) in data[..bytes]
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(&self.bases)
        {
            row[..8].copy_from_slice(&base.to_le_bytes());
            row[8..16].fill(0xff);
        }
        for (id, state) in data[bytes..].iter_mut().enumerate() {
            *state = u8::from(!resident(id));
        }
        self.table.upload(&data)
    }

    pub fn ways(&self) -> usize {
        self.bases.len()
    }

    fn metadata(&self) -> usize {
        TABLE * self.ways().div_ceil(WAYS).max(1)
    }

    pub fn active(&self) -> bool {
        !self.bases.is_empty()
    }

    pub fn route(
        &self,
        g: &Gpu,
        pointers: [Span; 2],
        record: Span,
        scratch: Span,
        verify: bool,
    ) -> Result<()> {
        let count = record.size() / 4;
        ensure!(self.active() && count > 0 && count <= 128);
        if verify {
            launch!(
                g,
                c"pair_cache_probe",
                1,
                128,
                self.table.part(self.metadata(), self.n),
                record,
                count as u32,
                self.n as u32
            );
            return Ok(());
        }
        ensure!(count <= 16 && scratch.size() >= JOB * count);
        ensure!(pointers.iter().all(|p| p.size() >= self.n * 8));
        let [up, down] = self.sizes;
        launch!(
            g,
            if self.ways() > WAYS {
                c"pair_cache_plan64"
            } else {
                c"pair_cache_plan"
            },
            1,
            32,
            self.table,
            pointers[0],
            pointers[1],
            record,
            scratch,
            self.bases.len() as u32,
            count as u32,
            self.n as u32,
            up as u32
        );
        grid!(
            g,
            c"pair_cache_fill",
            (up + down).div_ceil(16384),
            count,
            256,
            scratch,
            (up / 16) as u32,
            (down / 16) as u32
        );
        Ok(())
    }
}
