//! Quantized DFlash2 matrices. The caller owns the packed activations, so
//! the target's workspace and its size stay independent of the draft.
use super::*;

impl Matrix {
    pub(in crate::resident) fn draft(
        name: &str,
        data: Span,
        (enc, kind): (Encoding, u32),
        [cols, rows]: [usize; 2],
    ) -> Self {
        Self {
            label: format!("dflash.{}.{enc:?}", name.trim_end_matches(".weight")),
            data,
            enc,
            kind,
            blocks: Some(BlockKernel::Quant),
            cols,
            rows,
            stride: data.size(),
        }
    }

    /// Proposal rows use row-major vector dots, context tiles use MMQ.
    pub(in crate::resident) fn draft_layout(&self, n: usize) -> u32 {
        dense_layout(self.enc, n <= 8)
    }

    pub(in crate::resident) fn pack_rows(
        &self,
        g: &Gpu,
        x: Span,
        n: usize,
        layout: u32,
        work: Span,
    ) -> Result<()> {
        pack_into(g, x, (self.cols, self.cols), n, layout, None, work).map(|_| ())
    }

    pub(in crate::resident) fn packed_rows(
        &self,
        g: &Gpu,
        packed: Span,
        y: Span,
        n: usize,
    ) -> Result<()> {
        ensure!(self.rows.is_multiple_of(64) && y.size() >= n * self.rows * 4);
        if n <= 8 {
            #[cfg(feature = "wmma-trial")]
            if g.window.is_none() && self.trial_window(g, packed, y, n, true)? {
                return Ok(());
            }
            self.packed_mv(g, packed, y, n)
        } else {
            self.mmq(g, packed, y, n)
        }
    }
}
