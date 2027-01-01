//! Layer-major prompt execution. Only the weight transfer spans the group.
//! Attention, recurrence, normalization and expert arithmetic stay tile-local.
use super::*;
use crate::resident::weights::quant::Hc;
use weights::quant::{self, Routes, Table};

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(super) enum Schedule {
    /// Two tiles at a time.
    #[value(name = "2")]
    Pair,
    /// Up to four tiles at a time.
    #[value(name = "4")]
    Quad,
    /// Start with two tiles to reduce the first PLE wait, then use up to four.
    #[value(name = "2+4")]
    FirstPair,
}

impl Schedule {
    pub(super) fn width(self) -> usize {
        if self == Self::Pair { 2 } else { 4 }
    }
}

#[derive(Clone, Copy)]
struct Tile {
    streams: Span,
    code: Span,
    input: Span,
    gate: Span,
    shared: Span,
    mix: Span,
    packed: Span,
    exchange: (Span, Option<Span>),
}

pub(super) struct Group {
    tiles: Vec<Tile>,
    output: Span,
    routed: Span,
    spill: Span,
    end: usize,
}

// Leave a tail shorter than the GPU routing minimum for the ordinary path.
pub(super) fn lookahead(remaining: usize, tile: usize, width: usize) -> usize {
    let limit = remaining.min(width * tile);
    let tail = limit % tile;
    if limit > tile && tail < 128 {
        limit - tail
    } else {
        limit
    }
}

impl Runtime {
    // A fresh prompt has no live suffix. Protect all its KV rows, not just
    // those already written. None of these views may outlive prefill.
    pub(super) fn prefill_storage(&self, end: usize) -> Option<Group> {
        let t = self.tile;
        if self.cache.basin.is_some() {
            return None;
        }
        let schedule = self.gpu.policy.reuse_prefill?;
        if !self.gpu.policy.gpu_prompt_groups
            || self.stream.is_none()
            || self.loan.is_some()
            || self.gpu.window.is_some()
            || self.gpu.quant.is_none()
            || !self.gpu.images.is_empty()
            || t < 128
            || end <= t + 128
            || end > self.cache.ctx
            || self
                .weights
                .layers
                .iter()
                .any(|l| l.quant_weights().is_none())
        {
            return None;
        }
        #[cfg(feature = "dflash-eval")]
        if self.draft_taps.is_some() {
            return None;
        }
        let width = lookahead(end - 1, t, schedule.width()).div_ceil(t);
        let layout = |count| {
            Group::layout(
                t,
                end,
                self.cache.values.row_bytes(),
                &self.cache.kv,
                self.scratch,
                count,
            )
        };
        (2..=width).rev().find_map(layout)
    }

    pub(super) fn prefill_group(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        group: &Group,
        ids: &[u32],
        following: &[u32],
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<Span>> {
        let count = ids.len().div_ceil(self.tile);
        ensure!(
            (2..=group.width()).contains(&count)
                && ids.chunks(self.tile).all(|tokens| tokens.len() >= 128)
                && self.loan.is_none()
                && following.len() <= group.width() * self.tile
                && cursor.pos + ids.len() + following.len() <= group.end
                && ids.iter().chain(following).all(|&id| u64::from(id) < VOCAB)
        );
        poll()?;
        let mut next = *cursor;
        // Read the entire group behind the preceding group's computation.
        let ple_hash = pack.ple_hash()?;
        let rows: Vec<_> = ids
            .iter()
            .map(|&id| addresses(ple_hash, next.consume(id)))
            .collect();
        let mut ready = self
            .ple
            .as_mut()
            .context("missing Qwen4 PLE pipeline")?
            .take_polled(&rows, &mut poll)?;
        if ready.is_none() {
            self.ple
                .as_mut()
                .context("missing Qwen4 PLE pipeline")?
                .prefetch(&self.pool, rows.clone());
        }
        let g = &self.gpu;
        let global = &self.weights.global;
        let mut streams = Vec::with_capacity(count);
        for (tokens, tile) in ids.chunks(self.tile).zip(&group.tiles) {
            let rows = tile.streams.floats(0, tokens.len() * 8192);
            g.upload("tokens.h2d", tile.input, tokens)?;
            global.embed(g, Tokens::Rows(tile.input, tokens.len()), rows)?;
            streams.push(rows);
        }
        let mut counts = self
            .route_counts
            .as_ref()
            .map(|layers| vec![vec![vec![0; 256]; layers.len()]; count]);
        let stage = self.stream.as_mut().context("missing staging ring")?;
        for (i, layer) in self.weights.layers.iter().enumerate() {
            if let Some(p) = &g.diagnostics.profile {
                p.borrow_mut().layer(i.to_string());
            }
            let mut ops = Vec::with_capacity(count);
            let mut prepared = Vec::with_capacity(count);
            for (j, tokens) in ids.chunks(self.tile).enumerate() {
                poll()?;
                let tile = group.tiles[j];
                let n = tokens.len();
                let op = Ops {
                    gpu: g,
                    layer,
                    n,
                    pos: (cursor.pos + j * self.tile) as u32,
                    streams: streams[j],
                    code: tile.code.floats(0, n * 260),
                    input: tile.input.floats(0, n * 2304),
                    output: group.output.floats(0, n * 2048),
                    work: Self::split_buffers(self.scratch, n)[4],
                };
                if i == 1 {
                    if ready.is_none() {
                        ready = self
                            .ple
                            .as_mut()
                            .context("missing Qwen4 PLE pipeline")?
                            .take_polled(&rows, &mut poll)?;
                    }
                    let start = j * self.tile * 2048;
                    let data = ready.as_ref().context("missing grouped PLE rows")?;
                    g.upload("ple.h2d", op.input, &data[start..start + op.n * 2048])?;
                    if j + 1 == count {
                        self.ple
                            .as_mut()
                            .context("missing Qwen4 PLE pipeline")?
                            .recycle(ready.take().unwrap());
                        if following.len() >= 128 {
                            let mut ahead = next;
                            self.ple
                                .as_mut()
                                .context("missing Qwen4 PLE pipeline")?
                                .prefetch(
                                    &self.pool,
                                    following
                                        .iter()
                                        .map(|&id| addresses(ple_hash, ahead.consume(id)))
                                        .collect(),
                                );
                        }
                    }
                    op.ple(self.cache.conv.floats(90 * 8192, 9 * 8192))?;
                }
                let packed = op.read(Hc::Attention)?;
                if i % 4 == 3 {
                    op.sparse(i / 4, &self.cache, packed, false)?;
                } else {
                    op.delta(i - i / 4, &self.cache, packed)?;
                }
                op.inject_read(Hc::Ffn)?;
                let layer_counts = counts.as_mut().map(|c| c[j][i].as_mut_slice());
                prepared.push(op.prepare_tile(tile, layer_counts, self.pinned.batch.data())?);
                ops.push(op);
            }
            group.run(&ops, &prepared, stage)?;
            self.gpu_calls += ids.len() * 8;
            self.overflow_triples += prepared.iter().map(|p| p.plan.distinct).sum::<usize>();
        }
        // Decay routing heat exactly once per original tile, in token order.
        if let (Some(totals), Some(counts)) = (&mut self.route_counts, counts) {
            for (tokens, delta) in ids.chunks(self.tile).zip(counts) {
                for (total, used) in totals.iter_mut().flatten().zip(delta.into_iter().flatten()) {
                    *total += used;
                }
                if let Some(heat) = &mut self.heat {
                    heat.observe(totals, tokens.len());
                }
            }
        }
        *cursor = next;
        Ok(streams)
    }
}

struct Prepared {
    plan: prompt::Plan,
    x: (Span, Option<Span>),
}

impl Ops<'_> {
    fn prepare_tile(
        &self,
        tile: Tile,
        counts: Option<&mut [u32]>,
        pinned: &mut [f32],
    ) -> Result<Prepared> {
        let (g, l, n) = (self.gpu, self.layer, self.n);
        let router = self.input.floats(n * 2048, n * 256);
        l.mm(g, "ffn_gate_inp.weight", self.input, router, n)?;
        let first = l.host["ffn_gate_exps.weight"].first;
        let mix = tile.mix.floats(0, n * 16);
        let (plan, _) = prompt::Plan::build(
            g,
            router,
            mix,
            (first, l.slots.as_deref(), l.decode.map(|d| d.slots)),
            counts,
            pinned,
            prompt::Grouping::Fixed,
            || Ok(()),
        )?;
        plan.trace(g, mix, self.pos, first)?;
        self.prompt_gate(tile.gate)?;
        self.shared_expert(tile.shared.floats(0, n * 2048))?;
        let x = self.input.floats(0, n * 2048);
        let packed = quant::pack_tokens(g, l.expert_layout()?, x, tile.packed)?;
        Ok(Prepared {
            plan,
            x: (x, packed),
        })
    }
}

impl Group {
    pub(super) fn width(&self) -> usize {
        self.tiles.len()
    }

    fn layout(
        t: usize,
        end: usize,
        stride: usize,
        kv: &[Span],
        scratch: Span,
        count: usize,
    ) -> Option<Self> {
        let offset = (end * stride).next_multiple_of(4096);
        let mut free: Vec<_> = kv
            .iter()
            .filter(|s| s.size() > offset)
            .map(|s| s.part(offset, s.size() - offset))
            .collect();
        let mut take = |width: usize| {
            let bytes = (t * width * 4usize).next_multiple_of(256);
            let space = free.iter_mut().find(|s| s.size() >= bytes)?;
            let span = space.part(0, bytes);
            *space = space.part(bytes, space.size() - bytes);
            Some(span)
        };
        // Attention scratch is dead by the time routed projections start.
        // Keep two contiguous exchanges for pairs. For larger groups, reserve
        // the second one for the single slab crossing each split boundary.
        let exchange = t * 8 * 2048;
        let routed = t * 8 * 1028;
        if scratch.size() < (2 * exchange + routed) * 4 {
            return None;
        }
        let first = scratch.floats(0, exchange);
        let spill = scratch.floats(exchange, exchange);
        let mut reserve = |n, width| (0..n).map(|_| take(width)).collect::<Option<Vec<_>>>();
        // Reserve large, contiguous spans first. The one attention output is
        // reused serially, including during ordered reduction after projection.
        let streams = reserve(count, 8192)?;
        let halves = reserve(if count > 2 { 2 * (count - 1) } else { 0 }, 8192)?;
        let inputs = reserve(count, 2304)?;
        let shared = reserve(count, 2048)?;
        let output = take(2048)?;
        let mut tiles = Vec::with_capacity(count);
        for j in 0..count {
            let exchange = if j == 0 {
                (first, None)
            } else if count == 2 {
                (spill, None)
            } else {
                (halves[2 * j - 2], Some(halves[2 * j - 1]))
            };
            tiles.push(Tile {
                streams: streams[j],
                input: inputs[j],
                shared: shared[j],
                packed: take(1024)?,
                code: take(260)?,
                mix: take(16)?,
                gate: take(1)?,
                exchange,
            });
        }
        Some(Self {
            tiles,
            output,
            spill,
            routed: scratch.floats(2 * exchange, routed),
            end,
        })
    }

    fn run(&self, ops: &[Ops], p: &[Prepared], stage: &mut stream::Stream) -> Result<()> {
        let (g, l) = (ops[0].gpu, ops[0].layer);
        let matrices = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .map(|name| &l.host[name]);
        let project = |j: usize, layout, w, begin: usize, table: Table| {
            let (first, second) = self.tiles[j].exchange;
            let start = begin * 2048;
            let len = table.len() * 2048;
            let split = first.size() / 4;
            let project_into = |out| {
                quant::experts_packed(
                    g,
                    layout,
                    w,
                    p[j].x,
                    self.routed,
                    out,
                    Routes::Prepared(table),
                )
            };
            if start + len <= split {
                return project_into(first.floats(start, len));
            }
            let tail = second.context("missing exchange tail")?;
            if start >= split {
                return project_into(tail.floats(start - split, len));
            }
            // The MMQ output is contiguous. Only the slab straddling the
            // boundary needs two ordered device copies, never a host read.
            project_into(self.spill.floats(0, len))?;
            let left = split - start;
            first
                .floats(start, left)
                .copy_from(self.spill.floats(0, left))?;
            tail.floats(0, len - left)
                .copy_from(self.spill.floats(left, len - left))
        };
        let resident = l.quant_weights().context("missing resident experts")?;
        for (j, item) in p.iter().enumerate() {
            project(j, l.expert_layout()?, resident, 0, item.plan.resident)?;
        }
        let uploads = &p[0].plan.uploads;
        ensure!(
            p.iter()
                .all(|item| item.plan.uploads.len() == uploads.len())
        );
        for (index, upload) in uploads.iter().enumerate() {
            let mut pairs = 0;
            for item in p {
                let part = &item.plan.uploads[index];
                ensure!(part.ids() == upload.ids());
                pairs += part.table.len();
            }
            if pairs == 0 {
                continue;
            }
            let batch =
                stage.prepare_device(g, matrices, upload.ids(), Some(upload.table), None)?;
            stage.consume_with(g, batch, pairs, |layout, w| {
                for (j, item) in p.iter().enumerate() {
                    let part = &item.plan.uploads[index];
                    project(j, layout, w, part.begin, part.table)?;
                }
                Ok(())
            })?;
        }
        for (op, tile) in ops.iter().zip(&self.tiles) {
            op.mix_prompt(tile.shared, tile.exchange, tile.gate, tile.mix, false)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
