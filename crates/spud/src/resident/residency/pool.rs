//! Mixed-width decode replicas. Only the unused, aligned suffix of each
//! prompt buffer is eligible. Layer and expert counts belong to the caller.
use super::Span;
use crate::resident::{
    Gpu,
    gpu::{PageCopy, PageGrid},
};
use anyhow::{Result, ensure};

pub(super) const DESCRIPTOR: usize = PageCopy::BYTES;

/// One descriptor handles up to three page-sized sources and a contiguous
/// destination. Pairs with separate destinations use two descriptors.
#[cfg(feature = "matrix-trial")]
pub(in crate::resident) fn fill_pages(g: &Gpu, rows: Span, n: usize, pages: usize) -> Result<()> {
    ensure!(n > 0 && pages > 0 && n <= rows.size() / DESCRIPTOR);
    g.grid(
        c"fill_loan",
        "fill_loan",
        [pages, n],
        256,
        &mut [rows.into()],
    )
}

/// Reuse the prefill job list after the last reader on the compute stream.
/// The caller owns both the mapped and device allocations until the fence.
pub(in crate::resident) struct PageBatch<'a> {
    g: &'a Gpu,
    list: Span,
    descriptors: Vec<PageCopy>,
}

impl<'a> PageBatch<'a> {
    pub fn new(g: &'a Gpu, list: Span) -> Self {
        Self {
            g,
            list,
            descriptors: Vec::new(),
        }
    }
    pub fn push(&mut self, src: u64, dst: u64, bytes: usize) -> Result<()> {
        ensure!(self.list.size() >= PageCopy::BYTES);
        // SAFETY: the caller retains both spans until the queued copies finish.
        let copy = unsafe {
            PageCopy::checked(Span::from_addr(dst, bytes), &[Span::from_addr(src, bytes)])?
        };
        if self.descriptors.len() >= self.list.size() / PageCopy::BYTES {
            self.flush()?;
        }
        self.descriptors.push(copy);
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        if !self.descriptors.is_empty() {
            PageGrid::upload(self.list, &self.descriptors)?.launch(self.g)?;
            self.descriptors.clear();
        }
        Ok(())
    }
}

#[derive(Default)]
pub(in crate::resident) struct Pool(Vec<Span>);
impl Pool {
    pub fn protect(&mut self, span: &mut Span, live: usize) {
        let offset = live.next_multiple_of(256);
        if offset < span.size() {
            self.0.push(span.part(offset, span.size() - offset));
            *span = span.part(0, live);
        }
    }
    pub fn from_spans(space: &[Span]) -> Self {
        Self(space.to_vec())
    }
    pub fn take(&mut self, bytes: usize) -> Option<Span> {
        let size = bytes.checked_next_multiple_of(256)?;
        let s = self
            .0
            .iter_mut()
            .filter(|s| s.size() >= size)
            .min_by_key(|s| s.size())?;
        let out = s.part(0, bytes);
        *s = s.part(size, s.size() - size);
        Some(out)
    }
    pub fn pair(&mut self, up: usize, down: usize) -> Option<(Span, Span)> {
        let s = self.take(up.checked_add(down)?)?;
        Some((s.part(0, up), s.part(up, down)))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires native gfx1201"]
    fn device_loan_lists_cover_mixed_widths_and_reuse() -> Result<()> {
        use crate::resident::gpu::HostWeights;
        let mut gpu = Gpu::open_dense()?;
        let mut host = HostWeights::new(7 * 4096, true)?;
        for (i, byte) in host.iter_mut().enumerate() {
            *byte = (i * 73 + i / 4096) as u8;
        }
        let src = host.device().unwrap();
        let dst = gpu.alloc(host.len() + 32)?;
        dst.clear()?;
        let list = gpu.alloc(2 * PageCopy::BYTES)?;
        let mut batch = PageBatch::new(&gpu, list);
        assert!(batch.push(src.into(), dst.into(), 4095).is_err());
        assert!(batch.push(src.into(), dst.into(), 0).is_err());
        // Three entries on a two-entry list force one mid-batch flush.
        for (start, count) in [(0, 1), (1, 4), (5, 2)] {
            let bytes = count * 4096;
            batch.push(
                src.part(start * 4096, bytes).into(),
                dst.part(16 + start * 4096, bytes).into(),
                bytes,
            )?;
        }
        batch.flush()?;
        let mut out = vec![0u8; dst.size()];
        dst.read(&mut out)?;
        assert_eq!(out[..16], [0; 16]);
        assert_eq!(&out[16..16 + host.len()], &host[..]);
        assert_eq!(out[16 + host.len()..], [0; 16]);
        Ok(())
    }

    #[test]
    fn mixed_pairs_protect_the_live_prefix() {
        let mut pool = Pool::default();
        let mut span = /* SAFETY: retained expert slab or synthetic range in layout tests. */ unsafe { Span::from_addr(4096, 2048) };
        pool.protect(&mut span, 300);
        assert_eq!(span.size(), 300);
        let (a, b) = pool.pair(160, 600).unwrap();
        assert_eq!((u64::from(a), u64::from(b)), (4608, 4768));
        assert!(pool.pair(512, 512).is_none());
        assert_eq!(u64::from(pool.pair(384, 384).unwrap().0), 5376);
    }
}
