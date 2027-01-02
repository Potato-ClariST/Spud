//! Parameterized RDNA 4 operators. All spans belong to one resident GPU.
use super::{Gpu, Span, gpu::Argument};
use anyhow::{Context, Result, ensure};
use spud_format::{TransformerLayer, capabilities::dense_type, layout::Encoding};
pub(in crate::resident) mod act;
pub(in crate::resident) mod attn;
#[cfg(feature = "matrix-trial")]
pub(in crate::resident) mod decode;
pub(in crate::resident) mod dispatch;
pub(in crate::resident) mod draft_vocab;
pub(in crate::resident) mod embed;
pub(in crate::resident) mod gdp;
pub(in crate::resident) mod hc;
pub(in crate::resident) mod kv;
pub(in crate::resident) mod linear;
pub(in crate::resident) mod mix;
pub(in crate::resident) mod moe_nc;
pub(in crate::resident) mod norm;
pub(in crate::resident) mod pages;
pub(in crate::resident) mod rope;
pub(in crate::resident) mod sample;
pub(in crate::resident) mod sparse;
pub(in crate::resident) mod workspace;
// Public foundation for routed transformer graphs. Qwen4 retains its fused worker.
#[cfg_attr(not(test), allow(dead_code))]
pub(in crate::resident) mod moe;
#[cfg(test)]
pub(in crate::resident) mod tests;
fn ptr(value: Option<Span>) -> Argument {
    value.map_or(Argument::Buffer(0), Into::into)
}

#[derive(Clone, Copy)]
pub(in crate::resident) struct Matrix {
    pub data: Span,
    pub k: usize,
    pub n: usize,
    pub enc: Encoding,
}
impl Matrix {
    fn kind(self) -> Result<u32> {
        ensure!(
            self.k > 0
                && self.n > 0
                && self.k <= u32::MAX as usize
                && self.n <= u32::MAX as usize
                && self.enc.bytes(&[self.k as u64, self.n as u64])? <= self.data.size() as u64,
            "invalid matrix"
        );
        dense_type(self.enc).context("unsupported dense matrix")
    }
}
