//! Byte offsets within the single GPU scratch allocation after optional MTP load.
//! These are reservation checks. Execution still owns synchronization and lifetimes.
use super::*;

#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Region {
    pub(crate) offset: usize,
    pub(crate) bytes: usize,
}

#[derive(Debug, Serialize)]
pub(crate) struct Workspace {
    pub(crate) working: Region,
    pub(crate) mtp_tail: Region,
    pub(crate) expert_staging: Region,
    pub(crate) routing: Region,
    pub(crate) quant: Region,
    pub(crate) stage_slots: usize,
    pub(crate) stage_slot_bytes: usize,
    pub(crate) copy_streams: usize,
}

/// A high-end view of one or more equally sized owners. Offsets are relative
/// to each region. These are capacities between lend_on() and recall(), not
/// extra allocations or a prediction of how many replicas will be copied.
#[derive(Debug, Serialize)]
pub(super) struct Loan {
    regions: usize,
    region_bytes: usize,
    protected_prefix: usize,
    tail_offset: usize,
    alias_bytes_per_region: usize,
    pub(super) slots: usize,
}

pub(crate) fn aligned_end(base: usize, size: usize) -> usize {
    base.checked_add(size)
        .map_or(0, |addr| size.saturating_sub(addr % 16))
}

/// Both the capacity estimate and the device views use these byte offsets.
/// Walk backwards from the aligned absolute end, preserving any partial prefix.
pub(crate) fn slot_offsets(
    base: usize,
    size: usize,
    keep: usize,
    width: usize,
) -> impl ExactSizeIterator<Item = usize> + DoubleEndedIterator {
    let end = aligned_end(base, size);
    let count = if width > 0 && width.is_multiple_of(16) {
        end.saturating_sub(keep) / width
    } else {
        0
    };
    (0..count).map(move |i| end - (i + 1) * width)
}

impl Region {
    fn loan(self, keep: usize, regions: usize) -> Result<Loan> {
        ensure!(keep <= self.bytes, "protected prefix exceeds region");
        self.offset
            .checked_add(self.bytes)
            .context("region overflow")?;
        let mut offsets = slot_offsets(self.offset, self.bytes, keep, balance::TRIPLE);
        let slots = offsets.len();
        let bytes = slots * balance::TRIPLE;
        Ok(Loan {
            regions,
            region_bytes: self.bytes,
            protected_prefix: keep,
            tail_offset: offsets.next_back().unwrap_or(self.bytes),
            alias_bytes_per_region: bytes,
            slots: slots.checked_mul(regions).context("loan count overflow")?,
        })
    }
}

#[derive(Debug, Serialize)]
pub(super) struct Loans {
    protected_tokens: u64,
    pub(super) kv: Loan,
    pub(super) index: Loan,
    working: Loan,
    quant: Loan,
}

impl Loans {
    pub(super) fn scratch_slots(&self) -> usize {
        self.working.slots + self.quant.slots
    }
}

impl Workspace {
    pub(crate) fn partition(r: &Reserve, kernels: Kernels) -> Result<Self> {
        ensure!(
            (1..=MAX_TILE).contains(&r.prefill_tile),
            "invalid scratch tile"
        );
        let tile = r.prefill_tile as usize;
        let mut end = usize::try_from(r.gpu_scratch)?;
        // Runtime::load carves from the high end. Every region ends at the
        // next one's start, so the final prefix completes a disjoint cover.
        let mut take = |bytes| -> Result<Region> {
            end = end.checked_sub(bytes).context("GPU scratch exhausted")?;
            Ok(Region { offset: end, bytes })
        };
        let quant = take(if kernels.rdna4 {
            balance::quant_bytes(tile)
        } else {
            0
        })?;
        let routing = take(if kernels.device_routing { COUNT } else { 0 })?;
        let expert_staging = take(usize::try_from(r.expert_staging)?)?;
        // Mtp::load keeps hidden and saved pending state outside the working
        // span across target calls. Lookup-only verification has no draft tail.
        let mtp_tail = take(if r.mtp_weights > 0 {
            balance::DRAFT_TAIL
        } else {
            0
        })?;
        let working = Region {
            offset: 0,
            bytes: end,
        };
        // Runtime::split_buffers reserves 13,056 FP32 values per row before work.
        ensure!(working.bytes > tile * 13_056 * 4, "missing tile workspace");

        // Stream::new divides the ring equally. The Transfer consumer waits
        // for ready, then records used before the slot can be overwritten.
        ensure!(
            expert_staging
                .bytes
                .is_multiple_of(kernels.stage_slots() * 32),
            "misaligned staging slots"
        );
        let staged = expert_staging.bytes != 0;
        Ok(Self {
            working,
            mtp_tail,
            expert_staging,
            routing,
            quant,
            stage_slots: if staged { kernels.stage_slots() } else { 0 },
            stage_slot_bytes: expert_staging.bytes / kernels.stage_slots(),
            copy_streams: if staged { COPY_STREAMS } else { 0 },
        })
    }

    /// Check the cover before charging this single scratch allocation.
    pub(super) fn reserved_bytes(&self) -> Result<u64> {
        let mut cursor = 0usize;
        for span in [
            self.working,
            self.mtp_tail,
            self.expert_staging,
            self.routing,
            self.quant,
        ] {
            ensure!(span.offset == cursor, "overlap or gap in GPU scratch");
            cursor = cursor.checked_add(span.bytes).context("scratch overflow")?;
        }
        ensure!(
            self.stage_slots.checked_mul(self.stage_slot_bytes) == Some(self.expert_staging.bytes),
            "incomplete staging ring"
        );
        Ok(cursor as u64)
    }

    /// Balanced placement uses uniform triples. Pending index state lives in
    /// the mutable checkpoint and never lends bytes, even for the last group.
    pub(super) fn loans(
        &self,
        ctx: u64,
        protected: u64,
        format: KvValue,
        layers: usize,
    ) -> Result<Loans> {
        use balance::{META, PACK, WORK};
        ensure!(protected <= ctx, "protected range exceeds cache");
        let region = |rows: u64, stride: usize| -> Result<Region> {
            let bytes = usize::try_from(rows)?
                .checked_mul(stride)
                .context("cache overflow")?;
            Ok(Region { offset: 0, bytes })
        };
        let row = format.row_bytes();
        let kv = region(ctx, row)?;
        let index = region(ctx / 4, 512)?;
        let groups = protected.div_ceil(4).min(ctx / 4);
        Ok(Loans {
            protected_tokens: protected,
            kv: kv.loan(region(protected, row)?.bytes, layers)?,
            index: index.loan(region(groups, 512)?.bytes, layers)?,
            working: self.working.loan(WORK + META, 1)?,
            quant: self.quant.loan(PACK, 1)?,
        })
    }
}

pub(super) fn routing_bytes(spec: &spud_format::ModelSpec) -> usize {
    spec.expert_count()
        * if spec.compact_experts() {
            1
        } else {
            size_of::<spud_format::ExpertId>()
        }
}

// Compact a subset of equal-stride banks for a fresh prompt only. Six
// banks fit the widest projection workspace without a multi-GiB owner
// on a 256K Q8 cache. Each bank regains its full extent before decode.
pub(crate) const PROMPT_BANKS: usize = 6;

pub(super) fn prompt_host_extra(base: u64) -> u64 {
    // Current and lookahead PLE embeddings plus row metadata. Grouped
    // routing uses the original pinned exchange and device-only metadata.
    MAX_TILE.saturating_sub(base) * (2 * 2048 * 4 + 1024)
}

#[cfg(any(test, feature = "hip"))]
#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct PromptLayout {
    pub tile: usize,
    pub bank_stride: usize,
    pub work: Region,
    pub quant: Region,
}

#[cfg(any(test, feature = "hip"))]
pub(crate) fn prompt_layout(
    bank: usize,
    active_bytes: usize,
    scratch: usize,
    base: usize,
    pinned_rows: usize,
) -> Option<PromptLayout> {
    let bank_stride = active_bytes.checked_next_multiple_of(4096)?;
    // This ensures even the closest source and destination (bank 1)
    // are disjoint on expansion. Higher banks are copied first.
    if bank_stride == 0 || bank_stride > bank / 2 || base >= MAX_TILE as usize {
        return None;
    }
    let end = bank.checked_mul(PROMPT_BANKS)?;
    let offset = bank_stride.checked_mul(PROMPT_BANKS)?;
    let max = (scratch / (13_056 * 4))
        .min(pinned_rows)
        .min(MAX_TILE as usize);
    (1..=max / 128)
        .rev()
        .map(|blocks| blocks * 128)
        .take_while(|&tile| tile > base)
        .find_map(|tile| {
            let bytes = balance::quant_bytes(tile);
            let top = aligned_end(0, end.checked_sub(bytes)?) & !255;
            let len = top.checked_sub(offset)?;
            // MoE and attention use this span at different times. Include
            // enough space for a full index-score row and the alignment slack.
            (len >= tile * 27_712 * 4 + 16 * MIB as usize).then_some(PromptLayout {
                tile,
                bank_stride,
                work: Region { offset, bytes: len },
                quant: Region { offset: top, bytes },
            })
        })
}

#[cfg(test)]
mod tests;
