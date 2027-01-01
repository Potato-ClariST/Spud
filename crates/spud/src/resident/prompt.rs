//! Stable MMQ scheduling for streamed prompt tiles. The score matrix dies
//! after prompt_top8. Reuse it for the entire schedule until mix consumes
//! the last expert outputs. No device allocation or KV loan is needed.
use super::{Gpu, Span, weights::quant::Table};
use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
pub(super) enum Grouping {
    Compact,
    Adaptive,
    Fixed,
    PrefetchedPair,
}

pub(super) struct Upload {
    pub table: Table,
    pub begin: usize,
    ids: [usize; 16],
    used: usize,
}

impl Upload {
    pub fn ids(&self) -> &[usize] {
        &self.ids[..self.used]
    }
}

pub(super) struct Plan {
    pub resident: Table,
    pub uploads: Vec<Upload>,
    pub distinct: usize,
    pairs: Span,
}

impl Plan {
    // The host and the device agree on physical order, using consecutive
    // groups of overflow slots, compacting holes for single tiles.
    fn from_counts(
        table: Table,
        counts: &[u32; 256],
        first: usize,
        width: usize,
        capacity: usize,
        split: bool,
        fixed: bool,
    ) -> Self {
        let mut row = 0;
        let mut tile = 0;
        let mut tails = [0usize; 2];
        let mut take = |rows, tiles, tails: &mut [usize; 2]| {
            let batch = Table {
                tails: std::mem::take(tails),
                pairs: table.pairs.floats(row, rows),
                tiles: table.tiles.floats(3 * tile, 3 * tiles),
            };
            row += rows;
            tile += tiles;
            batch
        };
        let track = |tails: &mut [usize; 2], n: u32| {
            if split {
                match n % 64 {
                    1..=16 => tails[0] += 1,
                    17..=32 => tails[1] += 1,
                    _ => {}
                }
            }
        };
        let mut shape = |counts: &[u32]| {
            counts.iter().fold((0, 0), |(rows, tiles), &n| {
                track(&mut tails, n);
                (rows + n as usize, tiles + (n as usize).div_ceil(width))
            })
        };
        let (rows, tiles) = shape(&counts[..first]);
        let resident = take(rows, tiles, &mut tails);
        let mut touched = counts[first..]
            .iter()
            .enumerate()
            .filter(|(_, n)| fixed || **n != 0)
            .peekable();
        let mut uploads = Vec::with_capacity((256 - first).div_ceil(capacity));
        let mut begin = rows;
        let mut distinct = 0;
        while touched.peek().is_some() {
            let mut ids = [0; 16];
            let mut used = 0;
            let (mut rows, mut tiles) = (0, 0);
            for (id, &n) in touched.by_ref().take(capacity) {
                track(&mut tails, n);
                ids[used] = id;
                distinct += usize::from(n != 0);
                used += 1;
                rows += n as usize;
                tiles += (n as usize).div_ceil(width);
            }
            uploads.push(Upload {
                begin,
                table: take(rows, tiles, &mut tails),
                ids,
                used,
            });
            begin += rows;
        }
        Self {
            resident,
            uploads,
            distinct,
            pairs: table.pairs,
        }
    }

    /// `meanwhile` queues work that needs no routes. With FP16 prompts it runs
    /// on the GPU while the host reads the counts, otherwise before them.
    #[allow(clippy::too_many_arguments)]
    pub fn build<T>(
        g: &Gpu,
        scores: Span,
        mix: Span,
        placement: (usize, Option<&[spud_format::ExpertId]>, Option<Span>),
        counts: Option<&mut [u32]>,
        pinned: &mut [f32],
        grouping: Grouping,
        meanwhile: impl FnOnce() -> Result<T>,
    ) -> Result<(Self, Option<T>)> {
        let adaptive = matches!(grouping, Grouping::Adaptive);
        let fixed = matches!(grouping, Grouping::Fixed | Grouping::PrefetchedPair);
        let n = scores.size() / (256 * 4);
        let (first, map, published) = placement;
        let groups = n.div_ceil(32);
        let width = g.expert_kernels(n).width;
        ensure!((128..=8192).contains(&n) && mix.size() == n * 16 * 4 && first <= 256);
        ensure!(map.is_none_or(|m| m.len() == 256) && published.is_none_or(|s| s.size() == 256));
        #[cfg(test)]
        let reference = if g.diagnostics.prompt_audit.is_some() {
            let mut values = vec![0f32; n * 256];
            scores.read(&mut values)?;
            let mut routes = vec![];
            let mut weights = vec![0f32; n * 16];
            super::moe::group_routes(&values, first, &mut routes, &mut weights, None, map)?;
            Some((routes, weights))
        } else {
            None
        };
        // The result buffer is independent of the scores. Store winners
        // temporarily in the future mix rows, then normalize them in place.
        launch!(g, c"prompt_top8", n, 32, scores, mix);
        let mut offset = 0;
        let mut next = |words| {
            let span = scores.floats(offset, words);
            offset += words;
            span
        };
        let table = Table {
            tails: [0; 2],
            pairs: next(8 * n),
            tiles: next((3 * ((8 * n).div_ceil(width) + 256)).next_multiple_of(4)),
        };
        let ranks = next(8 * n);
        let histogram = next(groups * 256);
        let overlap = g.policy.prompt16;
        let coefficients = if g.policy.gpu_prompt_softmax || overlap {
            0
        } else {
            n * 8
        };
        let totals = next(256 + coefficients);
        let values = totals.floats(256, coefficients);
        let address = if coefficients == 0 {
            0
        } else {
            u64::from(values)
        };
        let runs = next(256 * 4);
        let slots = match (map, published) {
            (None, _) => 0,
            (Some(_), Some(s)) => u64::from(s),
            (Some(m), None) => {
                let slots = next(64);
                g.upload(
                    "prompt.slots.h2d",
                    slots,
                    &crate::resident::weights::compact_map(m)?,
                )?;
                u64::from(slots)
            }
        };
        launch!(
            g,
            c"prompt_count",
            groups,
            256,
            mix,
            crate::resident::gpu::Argument::Buffer(slots),
            n as u32,
            ranks,
            histogram,
            crate::resident::gpu::Argument::Buffer(address)
        );
        launch!(
            g,
            c"prompt_offsets",
            256,
            256,
            histogram,
            groups as u32,
            totals
        );
        // Read counts and the winning scores together. The existing pinned
        // activation exchange is idle on a streamed prompt tile.
        ensure!(pinned.len() >= 256 + coefficients);
        let host = &mut pinned[..256 + coefficients];
        let mut early = None;
        let physical: [u32; 256] = if overlap {
            let mut slot = g.counts.borrow_mut();
            if slot.is_none() {
                *slot = Some(super::gpu::CountMailbox::new()?);
            }
            let mailbox = slot.as_mut().unwrap();
            mailbox.publish(g, totals)?;
            early = Some(meanwhile()?);
            g.query_stream()?;
            mailbox.receive()?
        } else {
            g.download("prompt.groups.d2h", totals, host)?;
            std::array::from_fn(|i| host[i].to_bits())
        };
        // A nonfinite router row emits no IDs. Validate the complete count
        // before reading any uninitialized rank or dispatching a weight.
        ensure!(
            physical.iter().all(|&count| count <= n as u32)
                && physical.iter().sum::<u32>() as usize == n * 8,
            "nonfinite router"
        );
        launch!(
            g,
            c"prompt_batches",
            1,
            256,
            totals,
            first as u32,
            width as u32,
            g.policy.stage_triples as u32,
            runs,
            (adaptive && g.policy.split_mmq) as u32,
            fixed as u32
        );
        if coefficients != 0 {
            let rows = &mut host[256..];
            for row in rows.as_chunks_mut::<8>().0 {
                super::moe::normalize(row);
            }
            g.upload("prompt.weights.h2d", values, rows)?;
        }
        launch!(
            g,
            c"prompt_place",
            groups,
            256,
            ranks,
            histogram,
            totals,
            runs,
            n as u32,
            width as u32,
            table.pairs,
            table.tiles,
            mix,
            crate::resident::gpu::Argument::Buffer(address)
        );
        if let Some(freq) = counts {
            ensure!(freq.len() == 256);
            for (logical, count) in freq.iter_mut().enumerate() {
                *count += physical[map.map_or(logical, |m| m[logical] as usize)];
            }
        }
        let plan = Self::from_counts(
            table,
            &physical,
            first,
            width,
            g.policy.stage_triples,
            adaptive && g.policy.split_mmq,
            fixed,
        );
        if adaptive || matches!(grouping, Grouping::PrefetchedPair) {
            let mut stats = g.diagnostics.mmq_rows.get();
            for &count in &physical {
                let n = count as usize;
                stats[0] += n;
                stats[1] += n.next_multiple_of(64);
                stats[2] += n / 64 * 64
                    + match n % 64 {
                        0 => 0,
                        1..=16 => 16,
                        17..=32 => 32,
                        _ => 64,
                    };
            }
            g.diagnostics.mmq_rows.set(stats);
        }
        #[cfg(test)]
        if let (Some(audit), Some((routes, weights))) = (&g.diagnostics.prompt_audit, reference) {
            audit
                .borrow_mut()
                .check(plan.pairs, mix, &routes, &weights)?;
        }
        Ok((plan, early))
    }

    pub fn trace(&self, g: &Gpu, mix: Span, pos: u32, first: usize) -> Result<()> {
        if let Some(profile) = &g.diagnostics.profile
            && profile.borrow().sync_groups
        {
            let mut routes = vec![0u32; self.pairs.size() / 4];
            let mut weights = vec![0f32; mix.size() / 4];
            self.pairs.read(&mut routes)?;
            mix.read(&mut weights)?;
            profile.borrow_mut().routes(pos, first, &routes, &weights)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[derive(Default, Debug)]
pub(super) struct Audit {
    restore_host: bool,
    changed: usize,
    total: usize,
    max_error: f32,
}

#[cfg(test)]
impl Audit {
    fn check(&mut self, pairs: Span, mix: Span, routes: &[u32], reference: &[f32]) -> Result<()> {
        let mut actual = vec![0u32; routes.len()];
        pairs.read(&mut actual)?;
        ensure!(
            actual == routes,
            "physical assignment differs on common scores"
        );
        let mut weights = vec![0f32; reference.len()];
        mix.read(&mut weights)?;
        for (i, (&a, &b)) in weights.iter().zip(reference).enumerate() {
            if i % 16 >= 8 {
                ensure!(a == b, "incorrect scatter index");
            } else {
                self.changed += usize::from(a.to_bits() != b.to_bits());
                self.total += 1;
                self.max_error = self.max_error.max((a - b).abs());
                ensure!((a - b).abs() <= 2e-7, "normalization outside tolerance");
            }
        }
        if self.restore_host {
            mix.upload(reference)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
