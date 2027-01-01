//! Rust dispatch for gated GQA8. Qwen4's `qsa.hip` entry points bind the
//! two-head KV layout and sparse row format to the `gqa.hip` backend.
//! Qwen4 supplies the dense prefix and ordered positions for the remaining rows.
//! Selection and cache writes precede attention on the same ordered stream.
use super::operators::attn::{Gate, Partial, merge_splits};
use super::{Gpu, Span};
use crate::plan::KvValue;
use crate::plan::qwen4_attention::{
    KV_HEADS, OUTPUT_ROW, PARTIAL, POSITION_STRIDE, QUERY_HEADS, QUERY_ROW, QUERY_STRIDE, WIDTH,
};
use anyhow::{Result, ensure};
use std::ffi::CStr;

#[cfg(test)]
mod checks;
#[cfg(test)]
mod gqa16;

pub(super) enum Output {
    Rows(Span),
    Packed16(Span),
}

#[derive(Clone, Copy)]
pub(super) struct Gqa8 {
    pub format: KvValue,
    /// Number of visible cache tokens for the first query, including itself.
    pub first: u32,
    pub rows: usize,
    pub dense_rows: usize,
}

impl Gqa8 {
    fn kernel(self, packed: bool) -> &'static CStr {
        match (self.format, packed) {
            (KvValue::Q8, false) => c"gqa8",
            (KvValue::Q8, true) if self.rows >= 8 => c"gqa8_tile_half",
            (KvValue::Q8, true) => c"gqa8_packed",
            (KvValue::Q4, false) => c"gqa8_v4",
            (KvValue::Q4, true) => c"gqa8_v4_packed",
            (KvValue::Nvfp4, false) => c"gqa8_nvfp4",
            (KvValue::Nvfp4, true) => c"gqa8_nvfp4_packed",
        }
    }

    fn splits(self, verifying: bool) -> usize {
        // Verification preserves the serial greedy reduction order.
        let occupancy = if verifying { 1 } else { self.rows };
        let tokens = self.first as usize - 1 + self.rows;
        128usize
            .div_ceil(occupancy)
            .min(32)
            .min(tokens.div_ceil(16))
    }

    fn position_words(self) -> usize {
        (self.rows - self.dense_rows) * POSITION_STRIDE
    }

    #[cfg(test)]
    pub(super) fn launch(
        self,
        g: &Gpu,
        query: Span,
        cache: Span,
        positions: Span,
        workspace: Span,
        output: Output,
    ) -> Result<()> {
        self.launch_physical(g, query, cache, positions, workspace, output, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_physical(
        self,
        g: &Gpu,
        query: Span,
        cache: Span,
        positions: Span,
        workspace: Span,
        output: Output,
        paged: bool,
    ) -> Result<()> {
        let n = self.rows;
        ensure!(
            self.first > 0
                && (1..=crate::plan::MAX_TILE as usize).contains(&n)
                && self.dense_rows <= n,
            "invalid GQA8 dimensions"
        );
        let splits = self.splits(g.window.is_some());
        let (y, bytes) = match output {
            Output::Rows(span) => (span, 4),
            Output::Packed16(span) => {
                ensure!(
                    splits == 1 && g.window.is_none(),
                    "packed GQA needs a single prompt split"
                );
                // Attention reads and writes float8. The subsequent
                // merge stores eight 16-bit values per vector.
                ensure!(
                    u64::from(query).is_multiple_of(32)
                        && u64::from(workspace).is_multiple_of(32)
                        && u64::from(span).is_multiple_of(16),
                    "unaligned packed GQA8 buffers"
                );
                (span, 2)
            }
        };
        let len = n * QUERY_HEADS * splits * PARTIAL;
        let tokens = if paged {
            ensure!(
                n <= crate::plan::basin::WIDTH
                    && self.dense_rows == 0
                    && self.first as usize > crate::plan::basin::HOT
                    && self.format == crate::plan::KvValue::Q8
            );
            crate::plan::basin::LOCAL
        } else {
            self.first as usize - 1 + n
        };
        // Same products in another order, for prompts only.
        let kernel = match self.kernel(g.policy.packed_kv) {
            k if k == c"gqa8_tile_half"
                && g.policy.prompt16
                && n >= 128
                && splits == 1
                && g.window.is_none() =>
            {
                c"gqa8_tile_fast"
            }
            k => k,
        };
        ensure!(
            query.size() >= n * QUERY_ROW * 4
                && cache.size() >= tokens * self.format.row_bytes()
                && positions.size() >= self.position_words() * 4
                && y.size() >= n * OUTPUT_ROW * bytes
                && workspace.size() >= len * 4,
            "insufficient GQA8 buffers"
        );
        let partials = workspace.floats(0, len);
        #[cfg(feature = "matrix-trial")]
        let kernel = if kernel == c"gqa8_tile_fast" && KV_HEADS == 2 && WIDTH == 256 {
            g.prompt_gqa(n, &[query, partials], self.dense_rows == 0)
        } else {
            kernel
        };
        let mut clock = g.group_clock(n)?;
        grid!(
            g,
            kernel,
            splits * KV_HEADS,
            n,
            32,
            query,
            cache,
            positions,
            self.first,
            self.dense_rows as u32,
            partials
        );
        match output {
            Output::Rows(_) => merge(g, query, partials, splits, y, n)?,
            Output::Packed16(_) => {
                launch!(
                    g,
                    c"gqa8_merge_pack",
                    n * OUTPUT_ROW / 2048,
                    256,
                    partials,
                    query,
                    y,
                    n as u32
                );
            }
        }
        clock.mark("group.gqa8_merge")?;
        Ok(())
    }
}

/// The splits of `n` rows, times the sigmoid gate that follows each query.
pub(super) fn merge(
    g: &Gpu,
    query: Span,
    partials: Span,
    splits: usize,
    y: Span,
    n: usize,
) -> Result<()> {
    let at = Partial {
        stride: PARTIAL,
        values: 0,
        head: WIDTH,
    };
    let gate = Gate::Multiply(query.floats(WIDTH, query.size() / 4 - WIDTH), QUERY_STRIDE);
    let shape = [splits, n * QUERY_HEADS, WIDTH];
    merge_splits(g, (partials, at), Some(gate), y, shape)
}

#[cfg(test)]
mod tests;
