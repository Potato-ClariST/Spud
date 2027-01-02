//! Reuse idle VRAM between promotion and recall.
//! Adapted from Radiance a0958bd6 core/place/mover.{h,cpp} lend_from and
//! reclaim (Apache-2.0, Copyright 2026 Deadcode and the radiance contributors).
//! All temporary slots retain their host copy. The prompt and the loan
//! never overlap, so a single stream fence suffices for publication/recall.
use super::{Runtime, Span, gpu::Refresh, weights::quant::DeviceExperts};
pub(super) use crate::plan::balance::HOST_RESERVE;
#[cfg(test)]
use crate::plan::balance::TRIPLE;
use crate::plan::balance::{META, PACK, WORK};
use anyhow::{Context, Result, ensure};
use serde::Serialize;

#[cfg(test)]
use crate::plan::slots::mixed_offsets;
use crate::plan::slots::{packed_offsets, slot_pattern};

mod dynamic;
#[cfg(feature = "matrix-trial")]
mod pairs;
mod pool;
pub(super) use crate::ops::workspace::Pool;
pub(super) use dynamic::Dynamic;
#[cfg(feature = "matrix-trial")]
pub(super) use pairs::PairLoan;
pub(super) use pool::PageBatch;

mod priority;
pub(super) use priority::promotions;
mod slots;
pub(super) use slots::Slots;
// Only the byte-indexed Qwen4 wire adapter below uses a static map. Slot
// policy and workspace lending take the runtime geometry from each backend.
use spud_format::families::qwen4::{EXPERTS, LAYERS};
const N: usize = LAYERS * EXPERTS;
pub(super) const DECODE_HISTORY: u64 = 128;
pub(super) const LONG_PROMPT: usize = 1024;
pub(super) const DECODE_PROBE: usize = 16;
#[cfg(test)]
const STRIDES: [usize; 3] = [136 * 4096, 136 * 4096, 144 * 4096];

mod heat;
pub(super) mod history;
mod inline;
pub(super) use inline::InlineCopies;
mod loan;
#[cfg(feature = "matrix-trial")]
mod paced;
mod rolling;
#[cfg(feature = "matrix-trial")]
mod tags;
#[cfg(feature = "matrix-trial")]
mod verification;
mod views;
pub(super) use heat::*;
use rolling::*;
/// Counters count each distinct group once, including rejected rows.
#[derive(Default, Serialize)]
pub(super) struct WindowStats {
    pub hits: u64,
    pub fills: u64,
    pub hit_bytes: u64,
    pub written_bytes: u64,
    #[cfg(feature = "matrix-trial")]
    pub restored: u64,
}

#[derive(Default, Serialize, Clone, Copy)]
pub(super) struct Copies {
    pub scratch: usize,
    pub kv: usize,
    pub index: usize,
    pub dedicated: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub dynamic: usize,
    pub reused: usize,
    pub capacity: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub cache_slots: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub draft_cache_slots: usize,
    #[cfg(feature = "matrix-trial")]
    #[serde(skip_serializing_if = "is_zero")]
    pub upper_slots: usize,
    #[serde(skip_serializing_if = "is_zero")]
    pub cache_bytes: usize,
    pub skipped: usize,
}

/// Decode-only cache fills. Unlike ordinary replicas these addresses are
/// never exported for reuse across refreshes or prompt writes.
#[derive(Clone, Copy)]
pub(super) struct DraftSpace {
    pub kv: Span,
    pub row_bytes: usize,
    pub index: Span,
    pub workspace: Span,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl Copies {
    pub fn uploads(self) -> usize {
        self.scratch + self.kv + self.index + self.dedicated + self.dynamic - self.reused
    }
}

// Hints only. No addresses from an old loan are dereferenced. A slot
// must be offered again by the *new* reservation to skip its upload.
pub(super) type CacheSlots = std::collections::HashMap<u64, usize>;

pub(super) struct Loan {
    // end remains the request ceiling across refreshes. Only protected_end
    // may be written without recalling this generation of borrowed slots.
    pub end: usize,
    pub protected_end: usize,
    staging: Option<Span>,
    pub views: Vec<DeviceExperts>,
    pending: Option<Vec<DeviceExperts>>,
    #[cfg(feature = "matrix-trial")]
    paced: Option<paced::Batch>,
    refresh: Option<Refresh>,
    scratch: Span,
    quant: Span,
    cached: CacheSlots,
}

const HORIZON: usize = 512;

// A refresh typically occurs every 64 accepted tokens. The forward guard
// also fences a whole verification window if no refresh ran in time.
fn protected_end(end: usize, remaining: usize, rolling: bool) -> usize {
    if rolling {
        end - remaining.saturating_sub(HORIZON)
    } else {
        end
    }
}

impl Loan {
    pub fn publish(&mut self, stream: &Refresh) -> Result<bool> {
        #[cfg(feature = "matrix-trial")]
        ensure!(self.paced.is_none());
        if self.pending.is_some() && stream.ready()? {
            self.views = self.pending.take().unwrap();
        }
        Ok(self.pending.is_some())
    }

    #[cfg(test)]
    pub fn replica_count(&self) -> usize {
        self.cached.len()
    }

    pub fn release_slots(&mut self, prefill: bool) -> CacheSlots {
        // A turn can end part way through a staged refresh. Never pass an
        // unwritten or partially filled slot to the next placement.
        #[cfg(feature = "matrix-trial")]
        if self.paced.is_some() {
            return CacheSlots::new();
        }
        let mut previous = std::mem::take(&mut self.cached);
        if prefill {
            previous.retain(|&addr, _| {
                [self.scratch, self.quant]
                    .into_iter()
                    .chain(self.staging)
                    .all(|s| addr.wrapping_sub(u64::from(s)) >= s.size() as u64)
            });
        }
        previous
    }
}

impl Runtime {
    pub(in crate::resident) fn recalled_scratch_bytes(&self) -> usize {
        self.loan
            .as_ref()
            .map_or(self.scratch.size(), |loan| loan.scratch.size())
    }

    pub(in crate::resident) fn recall(&mut self) -> Result<()> {
        if let Some(loan) = &self.loan {
            if let Some(refresh) = &loan.refresh {
                refresh.wait_on_compute()?;
            }
            self.gpu.sync_compute()?;
            self.scratch = loan.scratch;
            self.gpu.quant = Some(loan.quant);
            self.loan = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
