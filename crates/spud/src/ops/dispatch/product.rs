use super::*;

/// Preserve the original complete-panel and split-tail schedules outside
/// the opt-in experiment. The common schedule supports both contracts.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::resident) enum Schedule {
    Whole,
    Split,
    Shared,
}

/// A contiguous product over already packed operands. Keeping the
/// producer separate preserves its rounding convention and scale groups.
pub(in crate::resident) struct Product {
    pub matrix: Matrix,
    pub input: Span,
    pub output: Span,
    pub rows: usize,
}

impl Product {
    pub fn launch(&self, g: &Gpu, label: &str, schedule: Schedule) -> Result<()> {
        let schedule = if shared(g) {
            Schedule::Shared
        } else {
            schedule
        };
        let Matrix { data, k, n: r, enc } = self.matrix;
        self.matrix.kind()?;
        let n = self.rows;
        let layout = dense_layout(enc, false);
        let required = packed_bytes(layout, k, n).context("invalid product shape")?;
        ensure!(n > 0 && self.input.size() >= required && n <= self.output.size() / 4 / r);
        ensure!(layout == 0 || enc == Q8_0 || r.is_multiple_of(64));
        let base = tile_kernel(enc, true)?;
        let (kernel, width) = if layout == 0 {
            (base, 64)
        } else {
            matrix_tile(enc, [k, r], n, schedule)?
        };
        // A partial 128-wide tile could read past the 64-row guard. Keep
        // the full activation pitch when launching its 64-wide tail.
        let pitch = u32::try_from(n.checked_add(64).context("activation pitch overflow")?)?;
        let launch = |symbol, width: usize, start: usize, count: usize| {
            let offset = start * 144;
            g.grid(
                symbol,
                label,
                [
                    r.div_ceil(if layout == 0 { 4 } else { width }),
                    count.div_ceil(width),
                ],
                width * 2,
                &mut [
                    data.into(),
                    self.input.part(offset, self.input.size() - offset).into(),
                    self.output.floats(start * r, count * r).into(),
                    u32::try_from(k)?.into(),
                    u32::try_from(r)?.into(),
                    u32::try_from(count)?.into(),
                    pitch.into(),
                    Argument::Buffer(0),
                ],
            )
        };
        let tail = if width == 128 { n % 128 } else { 0 };
        launch(kernel, width, 0, n - tail)?;
        if tail != 0 {
            launch(base, 64, n - tail, tail)?;
        }
        Ok(())
    }
}

#[test]
fn transposed_tail_and_native_layout_have_distinct_contracts() -> Result<()> {
    for enc in spud_format::capabilities::MATRIX_ENCODINGS {
        for rows in [1, 4, 127, 128, 129, 511, 512, 513] {
            for outputs in [128, 512, 2048] {
                let result = matrix_tile(enc, [2048, outputs], rows, Schedule::Shared);
                if dense_layout(enc, false) == 0 {
                    assert!(result.is_err(), "{enc:?}");
                } else {
                    let (_, width) = result?;
                    assert!(width == 64 || width == 128 && (rows % 128 == 0 || rows >= 512));
                }
            }
        }
    }
    Ok(())
}
