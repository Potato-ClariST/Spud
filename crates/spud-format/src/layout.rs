//! Layouts preserve encoded block bytes, including all scale and index bits.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

pub const PAGE: usize = 4096;

#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub enum Encoding {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_K,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    IQ1_M,
    MXFP4,
    NVFP4,
    Q1_0,
    Q2_0,
    TQ1_0,
    TQ2_0,
}

impl Encoding {
    /// (elements per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        use Encoding::*;
        match self {
            F32 => (1, 4),
            F16 | BF16 => (1, 2),
            Q4_0 | IQ4_NL => (32, 18),
            Q4_1 => (32, 20),
            Q5_0 => (32, 22),
            Q5_1 => (32, 24),
            Q8_0 => (32, 34),
            Q8_K => (256, 292),
            MXFP4 => (32, 17),
            NVFP4 => (64, 36),
            Q1_0 => (128, 18),
            Q2_0 => (64, 18),
            TQ1_0 => (256, 54),
            TQ2_0 => (256, 66),
            Q2_K => (256, 84),
            Q3_K => (256, 110),
            Q4_K => (256, 144),
            Q5_K => (256, 176),
            Q6_K => (256, 210),
            IQ2_XXS => (256, 66),
            IQ2_XS => (256, 74),
            IQ3_XXS => (256, 98),
            IQ1_S => (256, 50),
            IQ4_XS => (256, 136),
            IQ3_S => (256, 110),
            IQ2_S => (256, 82),
            IQ1_M => (256, 56),
        }
    }

    pub fn bytes(self, dims: &[u64]) -> Result<u64> {
        let (elements, bytes) = self.block();
        ensure!(
            (1..=4).contains(&dims.len()) && !dims.contains(&0),
            "invalid shape {dims:?}"
        );
        ensure!(
            dims[0].is_multiple_of(elements as u64),
            "{self:?} requires a multiple of {elements} elements per row, got {}",
            dims[0]
        );
        let row = (dims[0] / elements as u64)
            .checked_mul(bytes as u64)
            .context("row size overflow")?;
        dims[1..]
            .iter()
            .try_fold(row, |n, &d| n.checked_mul(d))
            .context("tensor size overflow")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    DenseLe,
    BlockLe,
    Ple4096,
}

impl Layout {
    pub fn for_tensor(encoding: Encoding, ple: bool) -> Self {
        if ple {
            Self::Ple4096
        } else if encoding.block().0 == 1 {
            Self::DenseLe
        } else {
            Self::BlockLe
        }
    }

    pub fn stored_bytes(self, enc: Encoding, dims: &[u64]) -> Result<u64> {
        let bytes = enc.bytes(dims)?;
        if self != Self::Ple4096 {
            return Ok(bytes);
        }
        ensure!(dims.len() == 2, "PLE must be a matrix");
        let row = bytes / dims[1];
        ensure!(row <= PAGE as u64, "PLE row exceeds page");
        dims[1]
            .div_ceil(PAGE as u64 / row)
            .checked_mul(PAGE as u64)
            .context("PLE size overflow")
    }
}
