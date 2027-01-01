//! Bound refresh bursts on the decode stream. Only publish complete layers.
//! Unpublished views retain mapped originals and already-valid replicas.
use super::{Loan, Result, Span, ensure, pool};
use crate::resident::Gpu;

use pool::DESCRIPTOR;

pub(super) struct Batch {
    descriptors: Span,
    pages: usize,
    per_step: usize,
    layer_ends: Vec<usize>,
    published: usize,
    issued: usize,
}

fn chunk(total: usize, width: usize, budget: usize, remaining: usize) -> usize {
    // Finish before the next regular refresh even if a layer is very wide.
    // The budget is soft for indivisible experts and short horizons.
    (budget / width)
        .max(total.div_ceil((remaining / 2).clamp(1, 32)))
        .max(1)
}

impl Batch {
    pub(super) fn new(
        descriptors: Span,
        width: usize,
        budget: usize,
        remaining: usize,
        counts: impl Iterator<Item = usize>,
    ) -> Result<Self> {
        ensure!(width > 0 && width.is_multiple_of(4096) && budget > 0 && remaining > 0);
        let mut total = 0;
        let layer_ends = counts
            .map(|count| {
                total += count;
                total
            })
            .collect::<Vec<_>>();
        ensure!(total > 0 && total.checked_mul(DESCRIPTOR) == Some(descriptors.size()));
        Ok(Self {
            descriptors,
            pages: width / 4096,
            per_step: chunk(total, width, budget, remaining),
            layer_ends,
            published: 0,
            issued: 0,
        })
    }
}

impl Loan {
    /// Stream order is the dependency between the page fill and the first
    /// consumer. The original slot map is untouched until recall.
    pub(in crate::resident) fn advance_paced(&mut self, g: &Gpu) -> Result<usize> {
        let Some(batch) = &mut self.paced else {
            return Ok(0);
        };
        let final_views = self.pending.as_ref().unwrap();
        ensure!(self.refresh.is_none() && final_views.len() == batch.layer_ends.len());
        let total = batch.descriptors.size() / DESCRIPTOR;
        let count = (total - batch.issued).min(batch.per_step);
        let rows = batch
            .descriptors
            .part(batch.issued * DESCRIPTOR, count * DESCRIPTOR);
        pool::fill_pages(g, rows, count, batch.pages)?;
        batch.issued += count;
        let ready = batch.layer_ends.partition_point(|&end| end <= batch.issued);
        self.views[batch.published..ready].copy_from_slice(&final_views[batch.published..ready]);
        batch.published = ready;
        if ready == final_views.len() {
            self.paced = None;
            self.pending = None;
        }
        Ok(count)
    }
}

#[test]
fn paced_copy_stays_inside_horizon() {
    for total in [1, 42, 739, 10240] {
        for remaining in [1, 16, 32, 64, 4096] {
            let n = chunk(total, 1703936, 64 << 20, remaining);
            assert!(total.div_ceil(n) <= remaining.min(32));
        }
    }
    assert_eq!(chunk(360, 1703936, 64 << 20, 112), 39);
}
