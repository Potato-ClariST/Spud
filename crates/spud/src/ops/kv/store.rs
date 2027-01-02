//! Dense KV storage. Sliding rings remain contiguous. Long global caches can
//! put all hot prefixes ahead of their suffixes without changing capacity.
use super::*;

pub struct Store {
    layers: Vec<Cache>,
    suffix: Option<Suffix>,
}

struct Suffix {
    start: usize,
    layers: Vec<Cache>,
    // The same device table serves both regions. A temporary offset into
    // pending (a batch spanning the boundary) leaves the binding invalid.
    bound: Option<bool>,
}

fn boundary(layout: &[(usize, usize)], ctx: usize, tile: usize) -> Option<usize> {
    let quantum = layout.iter().map(|&(_, w)| w).max()?.max(tile);
    let start = (ctx / 4 * 3) / quantum * quantum;
    (ctx / 4 >= quantum
        && layout.iter().any(|&(_, w)| w == 0)
        && layout
            .iter()
            .all(|&(_, w)| w == 0 || start.is_multiple_of(w)))
    .then_some(start)
}

impl Store {
    pub fn allocate(
        g: &mut Gpu,
        layout: &[(usize, usize)],
        table: Span,
        ctx: usize,
        tile: usize,
        partition: bool,
    ) -> Result<Self> {
        ensure!(ctx > 0 && tile > 0 && !layout.is_empty());
        let split = (cfg!(feature = "matrix-trial") && partition)
            .then(|| boundary(layout, ctx, tile))
            .flatten();
        let mut layers = Vec::with_capacity(layout.len());
        for &(bytes, window) in layout {
            let count = if window == 0 {
                split.unwrap_or(ctx)
            } else {
                ctx
            };
            let rows = KvRows::staged(bytes, count, tile, window)?;
            layers.push(Cache::allocate(g, rows)?);
        }
        let suffix = if let Some(start) = split {
            let mut late = layers.clone();
            for c in &mut late {
                if c.window == 0 {
                    c.live = g.alloc(KvRows::append(c.bytes, ctx - start)?.live)?;
                }
            }
            eprintln!("KV split start={start} end={ctx}");
            Some(Suffix {
                start,
                layers: late,
                bound: Some(false),
            })
        } else {
            None
        };
        descriptors(table, &layers)?;
        Ok(Self { layers, suffix })
    }

    pub fn layer(&self, i: usize) -> (Cache, Option<Span>) {
        let c = self.layers[i];
        let extra = self
            .suffix
            .as_ref()
            .filter(|_| c.window == 0)
            .map(|s| s.layers[i].live);
        (c, extra)
    }

    /// Temporary staging for a wider cold prompt. The original table and
    /// pending buffers remain intact, including on cancellation.
    pub fn prompt_view(
        &self,
        tile: usize,
        mut take: impl FnMut(usize) -> Option<Span>,
    ) -> Option<Self> {
        if self.suffix.is_some() {
            return None;
        }
        let mut layers = self.layers.clone();
        for layer in &mut layers {
            layer.pending = take(layer.bytes.checked_mul(tile)?)?;
        }
        Some(Self {
            layers,
            suffix: None,
        })
    }

    pub fn bind(&self, table: Span) -> Result<()> {
        ensure!(self.suffix.is_none());
        descriptors(table, &self.layers)
    }

    /// Keep the host journal in exactly the original per-layer byte order.
    pub fn visit(
        &self,
        position: usize,
        include_global: bool,
        copy: impl FnMut(Span, std::ops::Range<usize>) -> Result<()>,
    ) -> Result<()> {
        let layers = (0..self.layers.len()).map(|i| self.layer(i));
        visit_layers(layers, position, include_global, copy).map(|_| ())
    }

    pub fn commit(&mut self, g: &Gpu, table: Span, first: usize, rows: usize) -> Result<()> {
        let Some(s) = &mut self.suffix else {
            return commit(g, table, &self.layers, first, rows);
        };
        ensure!(KvRows::fits(first, rows, u32::MAX as usize, usize::MAX));
        let front = rows.min(s.start.saturating_sub(first));
        if front < rows {
            // Reject a malformed crossing before a prefix commit is enqueued.
            let start = first + front - s.start;
            ensure!(
                s.layers
                    .iter()
                    .all(|c| c.accepts(start, rows - front, front))
            );
        }
        let bind = |layers: &[Cache], bound: &mut Option<bool>, next: Option<bool>| -> Result<()> {
            // A previous dispatch can still be reading the old descriptor.
            if next.is_none() || *bound != next {
                g.sync_compute()?;
                *bound = None;
                descriptors(table, layers)?;
                *bound = next;
            }
            Ok(())
        };
        if front > 0 {
            bind(&self.layers, &mut s.bound, Some(false))?;
            commit(g, table, &self.layers, first, front)?;
        }
        if front == rows {
            return Ok(());
        }
        // The cut is a multiple of every sliding window. Rebasing therefore
        // preserves ring slots even when a single batch straddles the cut.
        let mut shifted;
        let tail = if front == 0 {
            &s.layers
        } else {
            shifted = s.layers.clone();
            for c in &mut shifted {
                let skip = front * c.bytes;
                ensure!(skip <= c.pending.size());
                c.pending = c.pending.part(skip, c.pending.size() - skip);
            }
            &shifted
        };
        bind(tail, &mut s.bound, (front == 0).then_some(true))?;
        commit(g, table, tail, first + front - s.start, rows - front)
    }
}

/// Visit the committed prefix in descriptor order. The returned offset
/// follows all live banks, ready for recurrent state in the same journal.
pub fn visit_committed(
    caches: &[Cache],
    position: usize,
    copy: impl FnMut(Span, std::ops::Range<usize>) -> Result<()>,
) -> Result<usize> {
    visit_layers(caches.iter().map(|&c| (c, None)), position, true, copy)
}

fn visit_layers(
    layers: impl Iterator<Item = (Cache, Option<Span>)>,
    position: usize,
    include_global: bool,
    mut copy: impl FnMut(Span, std::ops::Range<usize>) -> Result<()>,
) -> Result<usize> {
    let mut offset = 0usize;
    for (c, tail) in layers {
        let rows = if c.window == 0 {
            position
        } else {
            position.min(c.window)
        };
        let mut remaining = rows.checked_mul(c.bytes).context("KV prefix overflow")?;
        ensure!(
            c.bytes > 0 && remaining.saturating_sub(c.live.size()) <= tail.map_or(0, Span::size)
        );
        for span in [Some(c.live), tail].into_iter().flatten() {
            let end = offset
                .checked_add(span.size())
                .context("KV journal overflow")?;
            let n = span.size().min(remaining);
            if n != 0 && (include_global || c.window != 0) {
                copy(span, offset..offset + n)?;
            }
            // Unused capacity and omitted global rows retain their offsets.
            offset = end;
            remaining -= n;
        }
    }
    Ok(offset)
}

#[cfg(test)]
#[test]
fn global_partition_preserves_ring_positions() {
    assert_eq!(
        boundary(&[(544, 2048), (544, 0)], 262144, 1024),
        Some(196608)
    );
    assert_eq!(boundary(&[(544, 2048)], 262144, 1024), None);
    assert_eq!(boundary(&[(544, 0), (544, 2048)], 4096, 1024), None);
    assert_eq!(
        boundary(&[(544, 0), (544, 768), (544, 2048)], 16384, 1024),
        Some(12288)
    );
    assert_eq!(
        boundary(&[(544, 0), (544, 640), (544, 2048)], 16384, 1024),
        None
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    // Metadata only. These tests never dereference or transfer the spans.
    fn cache(bytes: usize, rows: usize, window: usize) -> Cache {
        Cache {
            live: /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x1000, rows * bytes) },
            pending: /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x9000, 5 * bytes) },
            window,
            bytes,
        }
    }

    #[test]
    fn kv_commit_checks_both_regions_before_a_split() {
        let global = cache(544, 8, 0);
        let ring = cache(544, 3, 3);
        assert!(global.accepts(6, 2, 0));
        assert!(!global.accepts(6, 3, 0));
        assert!(global.accepts(0, 3, 2));
        assert!(!global.accepts(0, 4, 2));
        assert!(ring.accepts(7, 5, 0));
        assert!(!ring.accepts(7, 6, 0));
        assert!(!cache(544, 2, 3).accepts(7, 1, 0));
        assert!(!cache(0, 8, 0).accepts(0, 1, 0));
        assert!(!ring.accepts(u32::MAX as usize, 1, 0));
    }

    #[test]
    fn kv_journal_keeps_full_bank_offsets_before_recurrent_state() -> Result<()> {
        let data = cache(544, 8, 0);
        let index = cache(256, 8, 0);
        let banks = [data, data, index, index];
        let mut visited = Vec::new();
        let end = visit_committed(&banks, 3, |_, range| {
            visited.push(range);
            Ok(())
        })?;
        assert_eq!(visited, [0..1632, 4352..5984, 8704..9472, 10752..11520]);
        assert_eq!(end, 2 * 8 * (544 + 256));
        assert_eq!(visit_committed(&banks, 0, |_, _| panic!())?, end);
        assert!(visit_committed(&banks, 9, |_, _| panic!()).is_err());
        Ok(())
    }

    #[test]
    fn kv_journal_preserves_ring_offsets_across_global_suffix() -> Result<()> {
        let prefix = cache(544, 6, 0);
        let suffix = /* SAFETY: layout test only. */ unsafe { Span::from_addr(0x8000, 2 * 544) };
        let ring = cache(544, 3, 3);
        let banks = [(prefix, Some(suffix)), (ring, None)];
        for (position, global, expected) in [
            (6, true, vec![0..3264, 4352..5984]),
            (7, true, vec![0..3264, 3264..3808, 4352..5984]),
            (8, false, std::iter::once(4352..5984).collect()),
        ] {
            let mut visited = Vec::new();
            let end = visit_layers(banks.into_iter(), position, global, |_, range| {
                visited.push(range);
                Ok(())
            })?;
            assert_eq!(visited, expected);
            assert_eq!(end, 11 * 544);
        }
        Ok(())
    }
}
