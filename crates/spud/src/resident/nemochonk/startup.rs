//! Heat is indexed by logical MoE ordinal, never by a device address.
//! Only complete mapped shadows can supply both immutable host tables.
use super::super::gpu::{HostWeights, WeightBuffer};
use super::*;
use crate::plan::hotset::Order;
use spud_format::Tensor;

impl Runtime {
    pub(in crate::resident) fn pair_ways(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| l.expert_table.as_ref()?.pairs())
            .map(|p| p.ways())
            .sum()
    }

    pub(in crate::resident) fn with_prior(
        source: &dyn WeightSource,
        ctx: usize,
        limits: &Limits,
        prior: &[u32],
        parallel: bool,
        stage: crate::resident::staging::Stage,
    ) -> Result<Self> {
        ensure!(prior.len() == source.spec().expert_count());
        let (rt, _) = budget::plan_and_allocate(
            source,
            ctx,
            Some(limits),
            Instant::now(),
            Some((prior, parallel, stage)),
        )?;
        Ok(rt)
    }

    pub(in crate::resident) fn start_history(&mut self, decode: bool) -> Option<Vec<Vec<u32>>> {
        self.committed = None;
        if self.tile <= 5 || self.work.hidden.is_some() {
            return None;
        }
        let mut rows = Vec::new();
        for table in self.layers.iter().filter_map(|w| w.expert_table.as_ref()) {
            if !table.direct() {
                return None;
            }
            rows.push(table.cache.as_ref()?.counts());
        }
        let n = self.spec.num_experts();
        if rows.len() * n != self.spec.expert_count() || rows.is_empty() {
            return None;
        }
        if decode {
            self.committed = Some(vec![vec![0; n]; rows.len()]);
        }
        Some(rows)
    }

    // The ordered target mailbox has already had its cache tags stripped.
    // A rejected suffix contributes neither a hit nor an extra row.
    pub(super) fn remember_prefix(&mut self, width: usize, keep: usize) -> Result<()> {
        ensure!((1..=3).contains(&width) && keep <= width);
        let top = self.spec.top_k();
        let totals = self.committed.as_mut().unwrap();
        for ((i, _), counts) in self
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| l.expert_table.is_some())
            .zip(totals)
        {
            let start = 1 + width + i * width * top;
            for &id in &self.record[start..start + keep * top] {
                *counts
                    .get_mut(id as usize)
                    .context("invalid committed expert")? += 1;
            }
        }
        Ok(())
    }
}

#[derive(Default, serde::Serialize)]
pub(super) struct Preload {
    #[serde(skip)]
    batch: Option<Span>,
    #[serde(skip_serializing_if = "is_zero")]
    staged_bytes: usize,
    read_and_allocate_s: f64,
    upload_s: f64,
    batched: usize,
    layers: usize,
    changed: usize,
    avoided_read_bytes: usize,
    prior_hits_before: u64,
    prior_hits_after: u64,
    prior_routes: u64,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}
impl Preload {
    pub fn new(batch: Option<Span>) -> Self {
        Self {
            batch,
            ..Default::default()
        }
    }
    pub fn mirrored(
        &mut self,
        source: &dyn WeightSource,
        tensors: [&Tensor; 2],
        device: &[Span],
        order: &Order,
        gpu: &Gpu,
        staged: Option<(HostWeights, HostWeights)>,
    ) -> Result<(HostWeights, HostWeights)> {
        let start = Instant::now();
        let (mu, md) = if let Some(ready) = staged {
            self.staged_bytes += ready.0.len() + ready.1.len();
            ready
        } else {
            let [up, down] = tensors;
            let mut mu = WeightBuffer::new(usize::try_from(up.stored_bytes)?, true)?;
            let read_down = || -> Result<_> {
                let mut md = WeightBuffer::new(usize::try_from(down.stored_bytes)?, true)?;
                md.read(&mut *source.reader()?, down.offset)?;
                md.finish()
            };
            // Worker owns only a bounded write capability. All HIP allocation,
            // deallocation and dispatch stays on the device owner thread.
            let md = if self.batch.is_some() {
                std::thread::scope(|scope| -> Result<_> {
                    let writer = mu.writer();
                    let offset = up.offset;
                    let read = std::thread::Builder::new()
                        .spawn_scoped(scope, move || writer.read(&mut *source.reader()?, offset))?;
                    let result = read_down();
                    read.join()
                        .map_err(|_| anyhow::anyhow!("expert read worker panicked"))??;
                    result
                })?
            } else {
                mu.read(&mut *source.reader()?, up.offset)?;
                read_down()?
            };
            (mu.finish()?, md)
        };
        self.read_and_allocate_s += start.elapsed().as_secs_f64();
        let start = Instant::now();
        for (mapped, &dst) in [&mu, &md].into_iter().zip(device) {
            let len = mapped.len();
            let ranges = order.spans(len, true)?;
            ensure!(ranges.iter().map(|r| r.len()).sum::<usize>() == dst.size());
            let stride = len / order.slots.len();
            if let Some(list) = self.batch
                && stride.is_multiple_of(4096)
                && list.size() >= 40
            {
                use super::super::residency::PageBatch;
                let src = mapped.device().context("missing mirrored source")?;
                let mut batch = PageBatch::new(gpu, list);
                // Queue equal-sized jobs so the grid has no empty page tail.
                let submitted = (|| -> Result<()> {
                    for (id, &slot) in order.slots.iter().enumerate() {
                        let at = slot as usize * stride;
                        if at < dst.size() {
                            batch.push(
                                src.part(id * stride, stride).into(),
                                dst.part(at, stride).into(),
                                stride,
                            )?;
                        }
                    }
                    batch.flush()
                })();
                // On every path, drain before a shadow could be released.
                gpu.sync()?;
                submitted?;
                self.batched += 1;
            } else {
                let mut offset = 0;
                for range in ranges {
                    let bytes = range.len();
                    dst.part(offset, bytes).upload(&mapped[range])?;
                    offset += bytes;
                }
            }
        }
        self.upload_s += start.elapsed().as_secs_f64();
        Ok((mu, md))
    }

    pub fn order(&mut self, counts: &[u32], vram: usize, bytes: usize) -> Result<Order> {
        let order = Order::new(counts, vram)?;
        self.layers += 1;
        self.changed += order.replacements();
        self.avoided_read_bytes += bytes;
        for (id, &hits) in counts.iter().enumerate() {
            let n = u64::from(hits);
            self.prior_routes += n;
            if id < vram {
                self.prior_hits_before += n;
            }
            if (order.slots[id] as usize) < vram {
                self.prior_hits_after += n;
            }
        }
        Ok(order)
    }
}
