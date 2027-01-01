//! Shape-limited dispatch for contiguous prompt work. Call after validation
//! of the original tensor format and geometry. No change to the operand ABI.
use super::{CStr, Gpu, Span};
use std::cell::Cell;

#[derive(Default, Debug)]
pub(in crate::resident) struct Schedule {
    mask: u8,
    seen: Cell<u8>,
}

const ATTN: u8 = 1;
const STATE: u8 = 2;
const MIX: u8 = 4;

impl Schedule {
    pub(in crate::resident) fn enable(&mut self, mode: &str) {
        self.mask |= match mode {
            "prompt-attn" => ATTN,
            "prompt-state" => STATE,
            "prompt-mix" => MIX,
            "prompt-fast" => ATTN | STATE | MIX,
            _ => unreachable!(),
        }
    }
}

impl Gpu {
    pub(in crate::resident) fn prompt_kernel(
        &self,
        name: &'static CStr,
        n: usize,
        vectors: &[Span],
    ) -> &'static CStr {
        self.prompt_dispatch(name, n, vectors, None)
    }

    pub(in crate::resident) fn prompt_gqa(
        &self,
        n: usize,
        vectors: &[Span],
        sparse: bool,
    ) -> &'static CStr {
        self.prompt_dispatch(c"gqa8_tile_fast", n, vectors, Some(sparse))
    }

    fn prompt_dispatch(
        &self,
        fallback: &'static CStr,
        n: usize,
        vectors: &[Span],
        sparse: Option<bool>,
    ) -> &'static CStr {
        let policy = &self.policy.matrix.prompt;
        if policy.mask == 0
            || !self.policy.prompt16
            || self.window.is_some()
            || self.capturing()
            || !(128..=8192).contains(&n)
            || vectors.iter().any(|p| !u64::from(*p).is_multiple_of(16))
        {
            return fallback;
        }
        let (group, bit, symbol) = match fallback.to_bytes() {
            b"gqa8_tile_fast" if sparse == Some(true) => (ATTN, 1, c"gqax_shared_stream"),
            b"gqa8_tile_fast" if sparse == Some(false) => (ATTN, 2, c"gqax_shared_mixed"),
            b"conv_tile_unit" if n >= 4096 => (STATE, 4, c"convx_stream"),
            b"gdn_w12_scan_packed" => (STATE, 8, c"gdnx_fac"),
            b"prompt_hc_q8" if n <= 895 => (MIX, 16, c"si8u_cols"),
            b"mmq_q8" if n <= 895 => (MIX, 32, c"si8d_panel"),
            _ => return fallback,
        };
        if policy.mask & group == 0 {
            return fallback;
        }
        if policy.seen.get() & bit == 0 {
            policy.seen.set(policy.seen.get() | bit);
            eprintln!("Prompt schedule {symbol:?} rows={n}");
        }
        symbol
    }
}
