//! Opt-in IQ3 gate/up with the native FP16 activation, scale and accumulator order.
use super::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

struct Kernels {
    xxs: Option<&'static CStr>,
    s: Option<&'static CStr>,
    trace: bool,
}

fn choices() -> &'static Kernels {
    static SELECTED: OnceLock<Kernels> = OnceLock::new();
    SELECTED.get_or_init(|| Kernels {
        xxs: match std::env::var("SPUD_FP16_IQ3_XXS").as_deref() {
            Ok("lean") => Some(c"fp_lean_10"),
            Ok("lut") => Some(c"fp_lut_10"),
            Ok("fast") => Some(c"fp_fast_10"),
            Ok("skip") => Some(c"fp_skip_10"),
            _ => None,
        },
        s: match std::env::var("SPUD_FP16_IQ3_S").as_deref() {
            Ok("lean") => Some(c"fp_lean_12"),
            Ok("lut") => Some(c"fp_lut_12"),
            Ok("fast") => Some(c"fp_fast_12"),
            Ok("skip") => Some(c"fp_skip_12"),
            _ => None,
        },
        trace: std::env::var_os("SPUD_I8_TRACE").is_some(),
    })
}

pub(super) fn choose(
    g: &Gpu,
    enc: Encoding,
    n: usize,
    tokens: usize,
    tiles: Span,
    pairs: Span,
) -> Option<&'static CStr> {
    // gate_up16 is already restricted to K = 2048, R = 512 and FP16 WMMA.
    if !matches!(enc, IQ3_XXS | IQ3_S)
        || !(128..=8192).contains(&tokens)
        || n == 0
        || n > 8 * tokens
        || n > 64 * (tiles.size() / 12)
        || !tiles.size().is_multiple_of(12)
        || pairs.size() < n * 4
        || g.policy.split_mmq
        || g.policy.indexed_mmq
        || g.capturing()
    {
        return None;
    }
    match enc {
        IQ3_XXS => choices().xxs,
        IQ3_S => choices().s,
        _ => None,
    }
}

pub(super) fn launched(enc: Encoding, kernel: &'static CStr, n: usize, tokens: usize) {
    static SEEN: AtomicU8 = AtomicU8::new(0);
    let bit = if enc == IQ3_XXS { 1 } else { 2 };
    if choices().trace || SEEN.load(Ordering::Relaxed) & bit == 0
        && SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0
    {
        eprintln!("fp16-prefill launched {kernel:?} tokens={tokens} pairs={n}");
    }
}
