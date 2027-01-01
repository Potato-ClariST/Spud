//! DSA Sparse Attention & Lightning Indexer operators for NemoChonk.
use super::*;

pub const IDX_DIM: usize = 128;
pub const IDX_HEADS: usize = 4;
#[allow(dead_code)]
pub const SCORE_BATCH: usize = 64;

#[derive(Clone, Copy)]
pub struct IdxCache {
    pub live: Span,
    pub pending: Span,
}

impl IdxCache {
    pub fn stage(self, g: &Gpu, k: Span, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && rows * IDX_DIM * 4 <= k.size() && rows * IDX_DIM * 2 <= self.pending.size()
        );
        grid!(g, c"op_idx_stage", 1, rows, 128, k, self.pending);
        Ok(())
    }
}

impl IdxCache {
    /// The FP16 keys as cache rows of bytes, for `kv::commit`.
    pub fn rows(self) -> kv::Cache {
        kv::Cache {
            live: self.live,
            pending: self.pending,
            window: 0,
            bytes: IDX_DIM * 2,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn score(
    g: &Gpu,
    iq: Span,
    iw: Span,
    cache: IdxCache,
    scores: Span,
    first: usize,
    row_offset: usize,
    batch_rows: usize,
    total_len: usize,
) -> Result<()> {
    let scale = 1.0f32 / ((IDX_DIM * IDX_HEADS) as f32).sqrt();
    ensure!(
        batch_rows > 0
            && total_len > 0
            && batch_rows * total_len * 4 <= scores.size()
            && (row_offset + batch_rows) * IDX_HEADS * IDX_DIM * 4 <= iq.size()
            && (row_offset + batch_rows) * IDX_HEADS * 4 <= iw.size()
            && first * IDX_DIM * 2 <= cache.live.size()
    );
    grid!(
        g,
        c"op_dsa_score",
        total_len.div_ceil(64),
        batch_rows,
        128,
        iq,
        iw,
        cache.live,
        cache.pending,
        scores,
        first as u32,
        row_offset as u32,
        total_len as u32,
        scale.to_bits()
    );
    Ok(())
}

/// The `top_k` best positions of each row in order, or every position it sees
/// and then `u32::MAX`. NaN and +infinity set `err_flag`. -infinity ranks last,
/// so it is taken only if a row has fewer finite scores. `state` lets a few long
/// rows spread across the card.
#[allow(clippy::too_many_arguments)]
pub fn topk(
    g: &Gpu,
    scores: Span,
    out_ids: Span,
    err_flag: Span,
    total_len: usize,
    top_k: usize,
    first: usize,
    row_offset: usize,
    batch_rows: usize,
    state: Option<Span>,
) -> Result<()> {
    let rows = pages::Pages {
        scores,
        stride: total_len,
        tokens: first + row_offset + 1,
        rows: batch_rows,
        page: 1,
        top: top_k,
        ggml: true,
    };
    let to = pages::Found {
        ids: (out_ids, top_k),
        error: (err_flag, 0),
    };
    match state.filter(|_| rows.distributed()) {
        Some(state) => rows.radix(g, to, state),
        None => rows.select(g, to),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn attend(
    g: &Gpu,
    q: Span,
    cache: kv::Cache,
    ids: Span,
    work: Span,
    out: Span,
    first: usize,
    top_k: usize,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    scale: f32,
    verify: bool,
) -> Result<()> {
    let d = 256usize;
    let group = heads.checked_div(kv_heads).context("missing KV heads")?;
    ensure!(
        rows > 0
            && kv_heads > 0
            && heads.is_multiple_of(kv_heads)
            && group.is_power_of_two()
            && top_k > 0
            && ids.size() >= rows * top_k * 4
            && cache.bytes == kv_heads * (d / 32) * 68
    );
    let full = verify && rows <= 5;
    let splits = top_k
        .div_ceil(16)
        .min(if full { 128 } else { (128 / rows).max(1) });
    let banks = group.div_ceil(16);
    ensure!(
        q.size() >= rows * heads * d * 4
            && out.size() >= rows * heads * d * 4
            && work.size() >= rows * splits * heads * (d + 2) * 4
    );
    // Each query row has its own list, so one wave takes one row.
    grid!(
        g,
        c"op_sparse_wave_256",
        kv_heads * splits * banks,
        rows,
        32,
        q,
        cache.live,
        cache.pending,
        ids,
        work,
        first as u32,
        top_k as u32,
        splits as u32,
        rows as u32,
        heads as u32,
        kv_heads as u32,
        scale.to_bits()
    );
    attn::merge(g, work, None, out, splits, rows * heads, d)
}
