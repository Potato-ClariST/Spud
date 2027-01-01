//! Sparse attention, block selection and KV cache updates.
use super::operators::pages::{Found, Pages};
use super::operators::{kv, norm};
use super::{Cache, Gpu, Ops, Span};
use crate::plan;
use crate::plan::qwen4_attention as qsa;
use anyhow::{Context, Result, ensure};

// Matches the 128-row threshold for streamed and wide expert tiles, so MTP
// and DFlash2 verification never reach the FP16 score path.
pub(super) const WMMA_SCORE_ROWS: usize = 128;

pub(super) fn attend(
    gpu: &Gpu,
    query: Span,
    cache: Span,
    positions: Span,
    [count, rows]: [usize; 2],
    sparse: bool,
    y: Span,
) -> Result<()> {
    ensure!(
        count > 0 && rows > 0 && count + rows <= qsa::POSITION_STRIDE && (!sparse || rows == 1),
        "invalid attention length {count} or row count {rows}"
    );
    grid!(
        gpu,
        c"attend",
        16,
        rows,
        256,
        query,
        cache,
        positions,
        count as u32,
        u32::from(sparse),
        y
    );
    Ok(())
}

#[cfg(test)]
pub(super) fn select_whole(
    g: &Gpu,
    scores: Span,
    stride: usize,
    dst: Span,
    tokens: usize,
    rows: usize,
) -> Result<()> {
    let (pages, to) = page_rows(scores, stride, dst, tokens, rows);
    pages.select(g, to)
}

#[cfg(test)]
pub(super) fn select_decode(g: &Gpu, scores: Span, dst: Span, tokens: usize) -> Result<()> {
    select_rows(g, scores, tokens / 4, dst, tokens, 1)
}

/// `n` rows of 512 key values and then as many rows of values into Qwen4's Q8
/// cache from position `start` on.
pub(super) fn store_q8(g: &Gpu, kv: Span, cache: Span, start: usize, n: usize) -> Result<()> {
    let row = plan::KvValue::Q8.row_bytes();
    let rows = [0, n * 512].map(|at| kv.floats(at, n * 512));
    kv::store(
        g,
        rows.into(),
        cache.part(start * row, n * row),
        512,
        n,
        false,
    )
}

/// Qwen4's rows of page scores and their position rows, whose last word is the
/// error of the row.
pub(super) fn page_rows(
    scores: Span,
    stride: usize,
    dst: Span,
    tokens: usize,
    rows: usize,
) -> (Pages, Found) {
    let ids = qsa::POSITION_STRIDE;
    let error = dst.floats(qsa::ERROR_WORD, dst.size() / 4 - qsa::ERROR_WORD);
    (
        Pages {
            scores,
            stride,
            tokens,
            rows,
            page: qsa::PAGE_SIZE,
            top: qsa::TOP_PAGES,
            ggml: false,
        },
        Found {
            ids: (dst, ids),
            error: (error, ids),
        },
    )
}

#[cfg(test)]
pub(super) fn select_rows(
    g: &Gpu,
    scores: Span,
    stride: usize,
    dst: Span,
    tokens: usize,
    rows: usize,
) -> Result<()> {
    let state = g.quant.context("missing decode workspace")?;
    let (pages, to) = page_rows(scores, stride, dst, tokens, rows);
    pages.radix(g, to, state)
}

#[cfg(test)]
pub(super) fn selected(scores: &[f32], tokens: usize) -> Vec<u32> {
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.select_nth_unstable_by(qsa::TOP_PAGES, |&a, &b| {
        scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
    });
    order.truncate(qsa::TOP_PAGES);
    order.sort_unstable();
    order
        .into_iter()
        .flat_map(|i| 4 * i as u32..4 * i as u32 + 4)
        .chain(4 * scores.len() as u32..tokens as u32)
        .collect()
}

impl Ops<'_> {
    fn heads(
        &self,
        x: Span,
        name: &str,
        heads: usize,
        stride: u32,
        rows: usize,
        pos: u32,
    ) -> Result<()> {
        let width = stride.min(256);
        let shape = [width as usize, stride as usize, 0];
        norm::fp32(self.gpu, x, self.layer.get(name), x, heads * rows, shape)?;
        self.gpu.rotate(x, heads, rows, stride, pos)
    }

    pub(super) fn sparse(
        &self,
        index: usize,
        cache: &Cache,
        packed: Option<Span>,
        cache_only: bool,
    ) -> Result<()> {
        let (g, l, n) = (self.gpu, self.layer, self.n);
        let query = self.work.floats(0, n * qsa::QUERY_ROW);
        let kv = self.work.floats(n * qsa::QUERY_ROW, n * 1024);
        let y = self.work.floats(n * 9216, n * qsa::OUTPUT_ROW);
        let raw = self.work.floats(n * 13312, n * 128);
        let iq = self.work.floats(n * 13440, n * 512);
        let positions = self.work.floats(n * 13952, n * qsa::POSITION_STRIDE);
        let aux = n * (13952 + qsa::POSITION_STRIDE.next_multiple_of(8)); // 32-byte aligned split accumulators
        let start = self.pos as usize;
        let max_blocks = cache.ctx / 4;
        let blocks = cache
            .blocks()
            .floats(index * max_blocks * 128, max_blocks * 128);
        let pending = cache.pending.floats(index * 128, 128);
        let [one, two, three, four, five, six, seven, eight] = g.versions(pending)?;
        l.project_input(g, "indexer.k_proj.weight", self.input, raw, n, packed)?;
        let completed = (start + n) / 4 - start / 4;
        // Verification needs every intermediate prefix. Ordinary
        // prefill can produce independent complete pages in parallel.
        launch!(
            g,
            c"compress",
            if g.window.is_some() {
                1
            } else {
                completed.max(1)
            },
            128,
            raw,
            pending,
            blocks,
            self.pos,
            n as u32,
            one,
            two,
            three,
            four,
            five,
            six,
            seven,
            eight
        );
        if completed > 0 {
            self.heads(
                blocks.floats(start / 4 * 128, completed * 128),
                "indexer.k_norm.weight",
                1,
                128,
                completed,
                (start / 4 * 4) as u32,
            )?;
        }

        let value = kv.floats(n * 512, n * 512);
        let shared = packed.is_none() && n > 1 && {
            // Issue all readers before another projection can reuse the Q8_1
            // scratch. A cache-only draft pass has no query consumer.
            let targets = [
                ("attn_k.weight", kv.floats(0, n * 512)),
                ("attn_v.weight", value),
                ("attn_q.weight", query),
            ];
            let count = if cache_only { 2 } else { 3 };
            l.try_shared_q8_prompt(g, self.input, n, &targets[..count])?
        };
        if !shared {
            l.project_input(g, "attn_k.weight", self.input, kv, n, packed)?;
            l.project_input(g, "attn_v.weight", self.input, value, n, packed)?;
        }
        #[cfg(test)]
        if shared {
            let [attention, experts] = g.diagnostics.shared_groups.get();
            g.diagnostics.shared_groups.set([attention + 1, experts]);
        }
        self.heads(kv, "attn_k_norm.weight", 2, 256, n, self.pos)?;
        #[cfg(test)]
        let fp32 = cache.fp32;
        #[cfg(not(test))]
        let fp32 = false;
        let mut bank = cache.kv[index];
        if let Some(b) = &cache.basin {
            ensure!(!fp32 && cache.values == plan::KvValue::Q8);
            bank = b.store(g, index, bank, kv, start, n)?;
        } else if fp32 {
            ensure!(
                n == 1 && start < cache.kv[index].size() / 4096,
                "FP32 diagnostic capacity"
            );
            launch!(g, c"test_store_f32", 4, 256, kv, cache.kv[index], self.pos);
        } else {
            let store = match cache.values {
                plan::KvValue::Q8 => None,
                plan::KvValue::Q4 => {
                    ensure!(g.quant.is_some(), "Q4 values require RDNA4 attention");
                    Some(c"store_kv_q4")
                }
                plan::KvValue::Nvfp4 => {
                    ensure!(g.quant.is_some(), "NVFP4 requires RDNA4 attention");
                    Some(c"store_kv_nvfp4")
                }
            };
            if let Some(store) = store {
                grid!(g, store, 32, n, 32, kv, cache.kv[index], self.pos);
            } else {
                store_q8(g, kv, cache.kv[index], start, n)?;
            }
            #[cfg(test)]
            if let Some(details) = &cache.details {
                details
                    .borrow_mut()
                    .cache_row(kv, cache.kv[index], start, cache.values)?;
            }
        }
        if cache_only {
            return Ok(());
        }
        if !shared {
            l.project_input(g, "attn_q.weight", self.input, query, n, packed)?;
        }
        self.heads(query, "attn_q_norm.weight", 16, 512, n, self.pos)?;

        // Writes can run ahead within a tile. Every attention row sees only
        // its own prefix, even across the first omitted group at token 2052.
        let dense = n.min(qsa::DENSE_LIMIT.saturating_sub(start));

        let gqa = g.quant.is_some() && !fp32;
        #[cfg(test)]
        let gqa = gqa && !g.policy.scalar_attention;
        ensure!(cache.basin.is_none() || gqa);
        if dense > 0 {
            #[cfg(test)]
            if let Some(sel) = &cache.selection {
                for t in 0..dense {
                    sel.borrow_mut().push((0..(start + t + 1) as u32).collect());
                }
            }
            if fp32 {
                launch!(
                    g,
                    c"test_attend_f32",
                    16,
                    256,
                    query,
                    cache.kv[index],
                    positions,
                    self.pos + 1,
                    0u32,
                    y
                );
            } else if !gqa {
                attend(
                    g,
                    query,
                    cache.kv[index],
                    positions,
                    [start + 1, dense],
                    false,
                    y,
                )?;
            }
        }
        if dense < n {
            l.project_input(g, "indexer.q_proj.weight", self.input, iq, n, packed)?;
            self.heads(iq, "indexer.q_norm.weight", 4, 128, n, self.pos)?;
            // Bound score storage independently of context. The final partial
            // group is never ranked. Extra scores in earlier rows are ignored.
            let stride = (start + n) / 4;
            let batch = ((self.work.size() / 4 - aux) / stride).min(n - dense);
            ensure!(batch > 0, "insufficient QSA workspace");
            let mut clock = g.group_clock(n)?;
            for t in (dense..n).step_by(batch) {
                let rows = batch.min(n - t);
                let scores = self.work.floats(aux, rows * stride);
                let queries = iq.floats(t * 512, rows * 512);
                // At long depth each wave amortizes its four query heads
                // over four block keys. Keep the short-row launch unchanged.
                let single = n == 1 && stride >= 32768 && g.policy.single_scores;
                // Two or more rows, including verify windows, read each key
                // once for up to four rows. All three kernels are bitwise equal.
                let tile = rows >= 2;
                // Prompt tiles of at least 128 rows may score with FP16 WMMA.
                // Decode and verification rows keep the exact FP32 kernels.
                if g.policy.wmma_scores && n >= WMMA_SCORE_ROWS && g.window.is_none() {
                    grid!(
                        g,
                        c"index_scores_wmma",
                        stride.div_ceil(1024),
                        rows.div_ceil(64),
                        128,
                        blocks,
                        queries,
                        scores,
                        stride as u32,
                        rows as u32
                    );
                } else if tile || single {
                    grid!(
                        g,
                        if single {
                            c"index_scores_single"
                        } else {
                            c"index_scores_tile"
                        },
                        stride.div_ceil(32),
                        rows.div_ceil(4),
                        256,
                        blocks,
                        queries,
                        scores,
                        stride as u32,
                        rows as u32
                    );
                } else {
                    grid!(
                        g,
                        c"index_scores",
                        stride.div_ceil(4),
                        rows,
                        128,
                        blocks,
                        queries,
                        scores,
                        stride as u32
                    );
                }
                clock.mark("group.index_scores")?;
                let selection = positions.floats(
                    (t - dense) * qsa::POSITION_STRIDE,
                    rows * qsa::POSITION_STRIDE,
                );
                // One CTA per row leaves a decode or verify query on a few
                // compute units. Spread each row across the card instead.
                let (pages, to) = page_rows(scores, stride, selection, start + t + 1, rows);
                if gqa && pages.distributed() {
                    // Index projections have finished and attention has not
                    // started yet.
                    let state = g.quant.context("missing decode workspace")?;
                    pages.radix(g, to, state)?;
                } else {
                    pages.select(g, to)?;
                }
                clock.mark("group.select_pages")?;
                #[cfg(test)]
                if let Some(probe) = &g.diagnostics.retrieval {
                    probe.borrow_mut().inspect(
                        index,
                        start + t..start + t + rows,
                        blocks,
                        queries,
                        scores,
                        selection,
                    )?;
                }
            }
            #[cfg(test)]
            if let Some(sel) = &cache.selection {
                let mut host = vec![0u32; (n - dense) * qsa::POSITION_STRIDE];
                positions.read(&mut host)?;
                for (t, row) in host
                    .as_chunks::<{ qsa::POSITION_STRIDE }>()
                    .0
                    .iter()
                    .enumerate()
                {
                    ensure!(row[qsa::ERROR_WORD] == 0, "invalid selection");
                    sel.borrow_mut().push(
                        row[..qsa::SELECTED + (start + dense + t + 1) % qsa::PAGE_SIZE].to_vec(),
                    );
                }
            }
            if !gqa {
                grid!(
                    g,
                    c"selected_attention",
                    16,
                    n - dense,
                    256,
                    query.floats(dense * qsa::QUERY_ROW, (n - dense) * qsa::QUERY_ROW),
                    cache.kv[index],
                    positions,
                    (start + dense + 1) as u32,
                    u32::from(fp32),
                    y.floats(dense * qsa::OUTPUT_ROW, (n - dense) * qsa::OUTPUT_ROW)
                );
            }
        }
        if gqa {
            // Page scores are dead after selection. GQA reuses just their tail
            // of the workspace, leaving the compacted position rows live.
            let room = self
                .work
                .size()
                .checked_sub(aux * 4)
                .context("GQA workspace")?;
            let workspace = self.work.part(aux * 4, room);
            use super::gqa::{Gqa8, Output};
            let projection = if n >= 128 && cache.values == plan::KvValue::Q8 && g.policy.packed_kv
            {
                l.output_projection16(g, "attn_output.weight", n)
            } else {
                None
            };
            let output = if projection.is_some() {
                Output::Packed16(y)
            } else {
                Output::Rows(y)
            };
            let paged = if let Some(b) = &cache.basin {
                b.remap(g, index, bank, positions, start, n)?
            } else {
                false
            };
            Gqa8 {
                format: cache.values,
                first: self.pos + 1,
                rows: n,
                dense_rows: dense,
            }
            .launch_physical(g, query, bank, positions, workspace, output, paged)?;
            if let Some(projection) = projection {
                return projection.product16(g, y, self.output, n);
            }
        }
        l.mm(g, "attn_output.weight", y, self.output, n)
    }
}
