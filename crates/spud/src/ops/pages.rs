//! The best scores of each attention row, in position order.
use super::*;

/// Rows at most this many select with the distributed radix kernels. Larger
/// prompt tiles already fill the card with one `select_pages` workgroup per row.
pub const RADIX_ROWS: usize = 8;
/// State of the distributed kernels for each row.
pub const RADIX_STATE: usize = 4096;

/// Consecutive rows of scores, `stride` apart. The first sees `tokens` tokens
/// and each other row one more than the row before it.
#[derive(Clone, Copy)]
pub struct Pages {
    pub scores: Span,
    pub stride: usize,
    pub tokens: usize,
    pub rows: usize,
    /// Tokens of a page: one or four.
    pub page: usize,
    pub top: usize,
    /// As in ggml, -infinity ranks below every finite score and both zeros tie.
    /// Otherwise every score is finite and -0 ranks below +0.
    pub ggml: bool,
}

/// Where the token positions go, and one error word per row or, with a stride of
/// zero, one word for all rows that only a failure writes.
#[derive(Clone, Copy)]
pub struct Found {
    pub ids: (Span, usize),
    pub error: (Span, usize),
}

impl Pages {
    fn check(self, to: Found) -> Result<usize> {
        let Self { rows, page, .. } = self;
        ensure!(rows > 0 && matches!(page, 1 | 4) && self.top > 0);
        let count = (self.tokens + rows - 1) / page;
        // The tokens after the last full page of a row follow its pages.
        let (most, last) = (page - 1, (self.tokens + rows - 1) % page);
        let span = |stride: usize, len: usize| ((rows - 1) * stride + len) * 4;
        ensure!(
            self.tokens > 0
                && self.stride >= count
                && self.scores.size() >= span(self.stride, count)
                && to.ids.0.size() >= span(to.ids.1, self.top * page + last)
                && (rows == 1
                    || (to.ids.1 >= self.top * page + most && to.ids.1.is_multiple_of(page)))
                && to.error.0.size() >= span(to.error.1, 1)
                && (page == 1 || u64::from(to.ids.0).is_multiple_of(16))
        );
        Ok(count)
    }

    /// One workgroup per row.
    pub fn select(self, g: &Gpu, to: Found) -> Result<()> {
        self.check(to)?;
        launch!(
            g,
            c"select_pages",
            self.rows,
            256,
            self.scores,
            to.ids.0,
            to.error.0,
            u32::try_from(self.tokens)?,
            u32::try_from(self.stride)?,
            u32::try_from(self.page)?,
            u32::try_from(self.top)?,
            u32::try_from(to.ids.1)?,
            u32::try_from(to.error.1)?,
            u32::from(self.ggml)
        );
        Ok(())
    }

    /// Whether the distributed kernels take these rows and are faster.
    pub fn distributed(self) -> bool {
        let count = (self.tokens + self.rows - 1) / self.page;
        self.rows <= RADIX_ROWS
            && (4096..=65536).contains(&count)
            && self.tokens / self.page > self.top
    }

    /// The same pages, with each row spread across the card.
    pub fn radix(self, g: &Gpu, to: Found, state: Span) -> Result<()> {
        let count = self.check(to)?;
        let rows = self.rows;
        ensure!(
            rows <= RADIX_ROWS
                && self.tokens / self.page > self.top
                && count <= 65536
                && state.size() >= rows * RADIX_STATE
        );
        let ranges = count.div_ceil(256);
        let tokens = u32::try_from(self.tokens)?;
        let stride = u32::try_from(self.stride)?;
        let [page, top] = [self.page as u32, u32::try_from(self.top)?];
        let [ids, error] = [to.ids.1, to.error.1].map(|v| v as u32);
        grid!(g, c"radix_init", 1, rows, 256, state, top);
        for shift in [24u32, 16, 8, 0] {
            grid!(
                g,
                c"radix_count",
                ranges,
                rows,
                256,
                self.scores,
                tokens,
                stride,
                state,
                shift,
                page,
                u32::from(self.ggml)
            );
            grid!(g, c"radix_digit", 1, rows, 256, state, shift);
        }
        grid!(
            g,
            c"radix_ranges",
            ranges,
            rows,
            256,
            self.scores,
            tokens,
            stride,
            state,
            page,
            u32::from(self.ggml)
        );
        grid!(
            g,
            c"radix_offsets",
            1,
            rows,
            256,
            state,
            to.ids.0,
            to.error.0,
            tokens,
            page,
            top,
            ids,
            error
        );
        grid!(
            g,
            c"radix_emit",
            ranges,
            rows,
            256,
            self.scores,
            tokens,
            stride,
            state,
            to.ids.0,
            page,
            ids,
            u32::from(self.ggml)
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The addresses are only checked, never read.
    #[test]
    fn output_rows_hold_their_tail_and_alignment() {
        let check = |[tokens, rows, page, stride, words]: [usize; 5]| {
            let scores = (tokens + rows).div_ceil(page);
            let pages = Pages {
                scores: /* SAFETY: synthetic spans only participate in range checks. */ unsafe { Span::from_addr(0x10000, rows * scores * 4) },
                stride: scores,
                tokens,
                rows,
                page,
                top: 512,
                ggml: false,
            };
            pages
                .check(Found {
                    ids: (
                        /* SAFETY: synthetic spans only participate in range checks. */
                        unsafe { Span::from_addr(0x100000, words * 4) },
                        stride,
                    ),
                    error: (
                        /* SAFETY: synthetic spans only participate in range checks. */
                        unsafe { Span::from_addr(0x200000, rows * 4) },
                        1,
                    ),
                })
                .is_ok()
        };
        for (shape, fits) in [
            // Three tokens follow the last full page.
            ([16387, 1, 4, 2048, 2051], true),
            ([16387, 1, 4, 2048, 2050], false),
            ([16384, 1, 4, 2048, 2048], true),
            // The tail of the last row counts, whichever row has the longest.
            ([16386, 2, 4, 2052, 2052 + 2051], true),
            ([16386, 2, 4, 2052, 2052 + 2050], false),
            ([16387, 2, 4, 2052, 2052 + 2048], true),
            // Records of four positions stay aligned from row to row.
            ([16386, 2, 4, 2051, 2 * 2051], false),
            // Rows of whole pages leave room for the tails between them.
            ([16386, 2, 4, 2048, 2048 + 2051], false),
            ([16384, 1, 1, 512, 512], true),
            ([16384, 2, 1, 512, 1024], true),
            ([16384, 2, 1, 511, 1023], false),
        ] {
            assert_eq!(check(shape), fits, "{shape:?}");
        }
    }
}
