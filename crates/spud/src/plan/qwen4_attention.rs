//! The v1 attention ABI. The planner, Rust dispatcher and HIP build consume
//! the same geometry. New families need their own row policy.
pub const KV_HEADS: usize = 2;
pub const WIDTH: usize = 256;

#[cfg(feature = "hip")]
pub use device::*;

#[cfg(feature = "hip")]
mod device {
    use super::{KV_HEADS, WIDTH};

    pub const QUERY_HEADS: usize = KV_HEADS * 8;
    pub const QUERY_STRIDE: usize = WIDTH * 2; // Q, then the sigmoid gate
    pub const QUERY_ROW: usize = QUERY_HEADS * QUERY_STRIDE;
    pub const OUTPUT_ROW: usize = QUERY_HEADS * WIDTH;
    pub const PARTIAL: usize = WIDTH + 8; // accumulator, reference, mass, padding
    pub const PAGE_SIZE: usize = 4;
    pub const TOP_PAGES: usize = 512;
    pub const SELECTED: usize = TOP_PAGES * PAGE_SIZE;
    // Up to three additional positions, then an error flag.
    pub const DENSE_LIMIT: usize = SELECTED + PAGE_SIZE - 1;
    pub const ERROR_WORD: usize = DENSE_LIMIT;
    pub const POSITION_STRIDE: usize = ERROR_WORD + 1;
}
