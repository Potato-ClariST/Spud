//! Shared scratch spans for GPU operators. A loan is only a view into
//! existing device allocations. The owner fences those views before reuse.
//! Loan strategy adapted from Radiance a0958bd6 core/place/mover.{h,cpp}
//! (Apache-2.0, Copyright 2026 Deadcode and the radiance contributors).
use super::{Span, kv::Cache};

#[derive(Default, Clone)]
pub(in crate::resident) struct Pool(Vec<Span>);
impl Pool {
    /// Keep the complete output and any uncommitted verification rows.
    pub fn decode_start(prompt: usize, limit: usize, verify: usize, ctx: usize) -> Option<usize> {
        let end = prompt.checked_add(limit)?.checked_add(verify)?;
        (end < ctx).then_some(end)
    }

    /// Plan all buffers in descending size order. A failed plan consumes
    /// nothing, so callers can retry with a smaller tile.
    pub fn layout<const N: usize>(&mut self, sizes: [usize; N]) -> Option<[Span; N]> {
        let mut trial = self.clone();
        let mut spans = [*trial.0.first()?; N];
        let mut order: [usize; N] = std::array::from_fn(|i| i);
        order.sort_unstable_by_key(|&i| std::cmp::Reverse(sizes[i]));
        for i in order {
            spans[i] = trial.take(sizes[i])?;
        }
        *self = trial;
        Some(spans)
    }

    pub fn protect(&mut self, span: &mut Span, live: usize) {
        let offset = live.next_multiple_of(256);
        if offset < span.size() {
            self.0.push(span.part(offset, span.size() - offset));
            *span = span.part(0, live);
        }
    }
    /// Only monotonically addressed banks have an unused tail. The caller
    /// must recall all loans before a commit beyond the protected prefix.
    pub fn lend_tail(&mut self, cache: Cache, end: usize) {
        if cache.window == 0 && cache.bytes != 0 && end < cache.live.size() / cache.bytes {
            let mut view = cache.live;
            self.protect(&mut view, end * cache.bytes);
        }
    }
    pub fn from_spans(space: &[Span]) -> Self {
        Self(space.to_vec())
    }
    pub fn extend(&mut self, other: Self) {
        self.0.extend(other.0);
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
    fn reserve_the_entire_verification_window() {
        assert_eq!(Pool::decode_start(100, 24, 3, 128), Some(127));
        assert_eq!(Pool::decode_start(100, 24, 4, 128), None);
        assert_eq!(Pool::decode_start(100, usize::MAX, 5, 128), None);
    }

    #[test]
    fn failed_layout_leaves_the_original_free_list() {
        // SAFETY: synthetic addresses are only used for layout calculations.
        let live = unsafe { Span::from_addr(4096, 1024) };
        let mut pool = Pool::from_spans(&[live]);
        assert!(pool.layout([512, 513]).is_none());
        let [small, large] = pool.layout([128, 768]).unwrap();
        assert_eq!((u64::from(small), u64::from(large)), (4864, 4096));
        assert!(pool.take(1).is_none());
    }

    #[test]
    fn kv_loan_skips_rings_and_protects_partial_pages() {
        // SAFETY: synthetic addresses are only used for layout calculations.
        let live = unsafe { Span::from_addr(4096, 4096) };
        let cache = Cache {
            live,
            pending: live,
            bytes: 544,
            window: 0,
        };
        let mut pool = Pool::default();
        pool.lend_tail(Cache { window: 4, ..cache }, 1);
        pool.lend_tail(cache, usize::MAX);
        assert!(pool.take(1).is_none());
        pool.lend_tail(cache, 3);
        assert_eq!(u64::from(pool.take(2304).unwrap()), 4096 + 1792);
        assert!(pool.take(1).is_none());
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
