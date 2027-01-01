//! A ring of pinned/device slots on two copy streams. A copy waits for the
//! previous consumer of its device slot. Host writes wait only for the
//! previous DMA on that slot's stream. Pinned host experts skip the host
//! buffer and copy directly to the slot.
use super::{
    Gpu, Span, cpu,
    gpu::{CopySource, Staged, Transfer},
    residency::InlineCopies,
    weights::quant,
};
use crate::plan::{COPY_STREAMS, STAGE_SLOTS};
use anyhow::{Context, Result, ensure};

pub struct Stream {
    slots: Vec<Transfer>,
    pub(super) device: Span,
    // Slots of the permanent ring. A prompt loan may add more.
    base: usize,
    next: usize,
    pub triples: usize,
    pub transfers: usize,
    pub pairs: usize,
    pub bytes: usize,
    /// Weight bytes filled from a previous request's device replicas.
    pub replica_bytes: usize,
    /// Host-to-device copy commands, one per batch when gathered on the CPU.
    pub copies: usize,
}

pub(super) struct Batch {
    index: usize,
    staged: Staged,
    w: [Span; 3],
    layout: quant::ExpertLayout,
    table: Option<quant::Table>,
    triples: usize,
    bytes: usize,
}

impl Batch {
    pub(super) fn bind(mut self, table: quant::Table, count: usize) -> Result<Self> {
        ensure!(self.triples == count, "prefetched batch size changed");
        self.table = Some(table);
        Ok(self)
    }
}

enum Metadata<'a> {
    Host { words: &'a [u32], count: usize },
    Device(Option<quant::Table>),
}

impl Stream {
    pub(super) fn traffic(&self) -> [usize; 6] {
        [
            self.triples,
            self.pairs,
            self.bytes,
            self.transfers,
            self.copies,
            self.replica_bytes,
        ]
    }

    // The device slots are views of scratch. Each slot owns one host buffer.
    pub(super) fn pinned_bytes(&self) -> Result<u64> {
        self.slots.iter().try_fold(0u64, |total, slot| {
            total
                .checked_add(slot.pinned_bytes()?)
                .context("staging byte count overflow")
        })
    }

    #[cfg(test)]
    pub fn new(buffer: Span) -> Result<Self> {
        Self::with_host_bytes(buffer, buffer.size())
    }

    #[cfg(test)]
    pub fn with_host_bytes(buffer: Span, host_bytes: usize) -> Result<Self> {
        Self::with_slots(STAGE_SLOTS, buffer, host_bytes)
    }

    pub(super) fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn with_slots(count: usize, buffer: Span, host_bytes: usize) -> Result<Self> {
        ensure!(count >= STAGE_SLOTS);
        ensure!(
            buffer.size().is_multiple_of(count * 4) && host_bytes.is_multiple_of(count * 4),
            "incomplete staging ring"
        );
        let size = buffer.size() / count;
        let mut slots: Vec<Transfer> = Vec::with_capacity(count);
        for i in 0..count {
            let share = (i >= COPY_STREAMS).then(|| &slots[i % COPY_STREAMS]);
            let slot = Transfer::new(buffer.part(i * size, size), host_bytes / count, share)?;
            slots.push(slot);
        }
        Ok(Self {
            slots,
            device: buffer,
            base: count,
            next: 0,
            triples: 0,
            transfers: 0,
            pairs: 0,
            bytes: 0,
            replica_bytes: 0,
            copies: 0,
        })
    }

    /// Bytes of one device slot.
    pub(super) fn slot_bytes(&self) -> usize {
        self.device.size() / self.base
    }

    /// Adds device slots for direct copies. They share the copy streams and
    /// have no host buffer for a route table. `shrink` must follow a device
    /// fence, unless the device has failed.
    pub(super) fn extend(&mut self, spans: impl IntoIterator<Item = Span>) -> Result<()> {
        ensure!(
            self.slots.len() == self.base,
            "staging ring already extended"
        );
        let size = self.slot_bytes();
        for span in spans {
            ensure!(span.size() >= size && u64::from(span).is_multiple_of(256));
            let share = &self.slots[self.slots.len() % COPY_STREAMS];
            let slot = Transfer::new(span.part(0, size), 4, Some(share))?;
            self.slots.push(slot);
        }
        Ok(())
    }

    pub(super) fn shrink(&mut self) {
        self.slots.truncate(self.base);
        self.next %= self.base;
    }

    // No compute-stream dependency is published here. Shared and resident
    // work can proceed until the first reader of this particular slot.
    pub(super) fn prepare(
        &mut self,
        g: &Gpu,
        matrices: [&cpu::Matrix; 3],
        routes: &[u32],
        tokens: usize,
        prior: Option<&InlineCopies>,
    ) -> Result<Batch> {
        ensure!(!routes.is_empty());
        let start = g.timer();
        let groups: Vec<_> = routes
            .chunk_by(|a, b| a & 255 == b & 255)
            .take(g.policy.stage_triples)
            .collect();
        let m = groups.len();
        let mut end = 0;
        let mut ids = [0; 16];
        for (local, group) in groups.iter().enumerate() {
            let id = (group[0] & 255) as usize;
            ensure!(id >= matrices[0].first);
            ids[local] = id - matrices[0].first;
            end += group.len();
        }
        // Gather only the touched triples. All rows of an expert,
        // including multiple WMMA tiles, share that one upload.
        let mut compact = Vec::with_capacity(end);
        for (i, group) in groups.iter().enumerate() {
            compact.extend(group.iter().map(|r| (r & !255) | i as u32));
        }
        let meta = quant::descriptors(&compact, 0, m, tokens, g.expert_kernels(tokens).width)?;
        self.upload(
            g,
            matrices,
            &ids[..m],
            Metadata::Host {
                words: &meta,
                count: end,
            },
            prior,
            start,
        )
    }

    pub(super) fn prepare_device(
        &mut self,
        g: &Gpu,
        matrices: [&cpu::Matrix; 3],
        ids: &[usize],
        table: Option<quant::Table>,
        prior: Option<&InlineCopies>,
    ) -> Result<Batch> {
        self.upload(g, matrices, ids, Metadata::Device(table), prior, g.timer())
    }

    fn upload(
        &mut self,
        g: &Gpu,
        matrices: [&cpu::Matrix; 3],
        ids: &[usize],
        metadata: Metadata<'_>,
        prior: Option<&InlineCopies>,
        start: Option<std::time::Instant>,
    ) -> Result<Batch> {
        let meta = match metadata {
            Metadata::Host { words, .. } => words,
            Metadata::Device(_) => &[],
        };
        let m = ids.len();
        ensure!((1..=g.policy.stage_triples.min(16)).contains(&m));
        // A host route table needs a slot with its own host buffer.
        let index = match metadata {
            Metadata::Host { .. } => self.next % self.base,
            Metadata::Device(_) => self.next,
        };
        self.next = (index + 1) % self.slots.len();
        let slot = &mut self.slots[index];
        let sizes = matrices.map(|mat| m * quant::expert_bytes(mat.encoding));
        let bytes = sizes.iter().sum::<usize>();
        let meta_size = meta.len() * 4;
        let direct = !g.policy.host_gather
            && matrices
                .iter()
                .all(|mat| mat.overflow.is_none() && mat.data.pinned());
        let mut local = 0;
        let staged = if direct {
            // Pinned experts go straight from their host rows to the device
            // slot, one copy per run of adjacent IDs. Only a host route table
            // passes through this slot's own buffer, so only it waits here
            // for the previous copy from that buffer. The copies read host
            // rows after this returns. Promotion and undo already fence
            // before rewriting mapped rows.
            let mut copies = Vec::with_capacity(3 * m + 1);
            let mut sources = [None; 16];
            if let Some(plan) = prior {
                for (i, id) in ids.iter().enumerate() {
                    if let Some(src) = plan.source(matrices[0].first + id) {
                        ensure!(src.size() == bytes / m, "wrong expert triple size");
                        sources[i] = Some(src);
                        local += src.size();
                    }
                }
            }
            let mut component = 0;
            for mat in matrices {
                let stride = quant::expert_bytes(mat.encoding);
                let mut i = 0;
                while i < m {
                    if let Some(src) = sources[i] {
                        copies.push(CopySource::Replica(src.part(component, stride)));
                        i += 1;
                    } else {
                        let start = i;
                        i += 1;
                        while i < m
                            && sources[i].is_none()
                            && ids[i - 1].checked_add(1) == Some(ids[i])
                        {
                            i += 1;
                        }
                        copies.push(CopySource::weights(
                            &mat.data,
                            ids[start],
                            i - start,
                            stride,
                        )?);
                    }
                }
                component += stride;
            }
            if meta_size != 0 {
                let wait = g.timer();
                let buf = slot.prepare()?;
                g.record("stream.slot_wait", wait, 0);
                // The GPU table still follows the triples. Its pinned source
                // starts at zero because no weights pass through this buffer.
                let table = buf
                    .get_mut(..meta_size)
                    .context("stream metadata overflow")?;
                write_words(table, meta);
                copies.push(CopySource::Prepared(meta_size));
            }
            // SAFETY: the pinned weights and replicas outlive consumption.
            let staged = slot.enqueue_sources(&copies)?;
            g.record("stream.direct", start, bytes - local + meta_size);
            self.copies += copies
                .iter()
                .filter(|s| !matches!(s, CopySource::Replica(_)))
                .count();
            staged
        } else {
            let wait = g.timer();
            let buf = slot.prepare()?;
            g.record("stream.slot_wait", wait, 0);
            let gather = g.timer();
            ensure!(bytes + meta_size <= buf.len(), "stream slot overflow");
            let mut offset = 0;
            for mat in matrices {
                let stride = quant::expert_bytes(mat.encoding);
                for &id in ids {
                    buf[offset..offset + stride].copy_from_slice(mat.range(id * stride, stride)?);
                    offset += stride;
                }
            }
            write_words(&mut buf[bytes..bytes + meta_size], meta);
            g.record("stream.gather", gather, bytes);
            self.copies += 1;
            slot.enqueue(bytes + meta_size)?
        };
        g.record("stream.stage", start, bytes - local + meta_size);
        // Only resident diagnostics query events. No waits or extra events
        // on ordinary inference. Count each physical slot once, even on wrap.
        if let Some(profile) = &g.diagnostics.profile {
            let (mut held, mut pending) = (0, 0);
            for slot in &self.slots {
                let (payload, copy) = slot.sampled_bytes()?;
                held += payload;
                pending += copy;
            }
            profile.borrow_mut().staging(
                staged.span.size() - local,
                self.device.size(),
                held,
                pending,
            )?;
        }
        let mut offset = 0;
        let w = sizes.map(|len| {
            let w = staged.span.part(offset, len);
            offset += len;
            w
        });
        let table = match metadata {
            Metadata::Device(table) => table,
            Metadata::Host { count, .. } => Some(quant::Table {
                tails: [0; 2],
                pairs: staged.span.part(bytes, count * 4),
                tiles: staged.span.part(bytes + count * 4, meta_size - count * 4),
            }),
        };
        Ok(Batch {
            layout: quant::ExpertLayout::new(
                matrices[0].encoding,
                matrices[1].encoding,
                matrices[2].encoding,
            )?,
            index,
            staged,
            w,
            table,
            triples: m,
            bytes: bytes - local,
        })
    }
    pub(super) fn run(
        &mut self,
        g: &Gpu,
        matrices: [&cpu::Matrix; 3],
        routes: &[u32],
        (x, packed, work, out): (Span, Option<Span>, Span, Span),
        mut copies: Option<&mut InlineCopies>,
        mut early: Option<Batch>,
    ) -> Result<()> {
        let mut begin = 0;
        while begin < routes.len() {
            let batch = match early.take() {
                Some(first) => first,
                None => self.prepare(
                    g,
                    matrices,
                    &routes[begin..],
                    x.size() / (2048 * 4),
                    copies.as_deref(),
                )?,
            };
            let table = batch.table.context("missing host route table")?;
            let len = table.len();
            let y = out.floats(begin * 2048, len * 2048);
            self.consume_with(g, batch, len, |layout, w| {
                quant::experts_packed(
                    g,
                    layout,
                    w,
                    (x, packed),
                    work,
                    y,
                    quant::Routes::Prepared(table),
                )?;
                if let Some(plan) = &mut copies {
                    plan.keep(&routes[begin..begin + len], layout, w)?;
                }
                Ok(())
            })?;
            begin += len;
        }
        Ok(())
    }

    pub(super) fn consume(
        &mut self,
        g: &Gpu,
        batch: Batch,
        x: (Span, Option<Span>),
        work: Span,
        out: Span,
    ) -> Result<()> {
        let table = batch.table.context("missing staged route table")?;
        self.consume_with(g, batch, table.len(), |layout, w| {
            quant::experts_packed(g, layout, w, x, work, out, quant::Routes::Prepared(table))
        })
    }

    // The slot's completion event must follow every reader of this upload.
    pub(super) fn consume_with(
        &mut self,
        g: &Gpu,
        batch: Batch,
        pairs: usize,
        run: impl FnOnce(quant::ExpertLayout, [Span; 3]) -> Result<()>,
    ) -> Result<()> {
        let Batch {
            layout,
            index,
            staged,
            w,
            table: _,
            triples,
            bytes,
        } = batch;
        let slot = &mut self.slots[index];
        let probe = g.diagnostics.prefill_costs.as_ref();
        let stamp = match probe {
            Some(p) => p.borrow_mut().start_wait()?,
            None => None,
        };
        slot.consume(staged, g.diagnostics.profile.as_ref(), |_| {
            if let (Some(p), Some(addr)) = (probe, stamp) {
                p.borrow().end_wait(addr)?;
            }
            run(layout, w)
        })?;
        self.triples += triples;
        self.transfers += 1;
        self.pairs += pairs;
        self.bytes += bytes;
        self.replica_bytes += w.iter().map(|s| s.size()).sum::<usize>() - bytes;
        Ok(())
    }
}

fn write_words(dst: &mut [u8], words: &[u32]) {
    for (dst, value) in dst.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        dst.copy_from_slice(&value.to_le_bytes());
    }
}

#[cfg(test)]
mod tests;
