use super::*;

impl Matrix {
    /// GGUF files keep routers in FP32, usually copied from BF16 weights.
    pub(super) fn router(&self, name: &str) -> bool {
        name == "ffn_gate_inp.weight" && self.enc == F32 && self.blocks.is_none()
    }

    pub(super) fn mark_halves(&mut self, exact: bool) {
        self.blocks = exact.then_some(BlockKernel::Halves);
    }

    pub(super) fn plane_rows(
        &self,
        gpu: &Gpu,
        input: [Span; 2],
        count: usize,
        pitch: usize,
    ) -> Result<()> {
        let m = crate::ops::Matrix {
            data: self.data,
            enc: self.enc,
            k: self.cols,
            n: self.rows,
        };
        use crate::ops::dispatch::{PlaneMath, plane};
        let math = if self.enc == BF16 || matches!(self.blocks, Some(BlockKernel::Halves)) {
            PlaneMath::Bf16Parts
        } else {
            PlaneMath::Wave
        };
        plane(gpu, &self.label, m, input, count, pitch, math)
    }
}
