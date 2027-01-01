//! Isolated builds only. Fused expert prefill with the original down operand.
use super::*;
use std::sync::{OnceLock,atomic::{AtomicU32,Ordering}};

#[derive(Default)]
struct Options {
    iq3: bool,
    iq4: bool,
    ahead4: bool,
    trace: bool,
    min_pairs: usize,
    min_tokens: usize,
    max_tokens: usize,
    max_rows: usize,
}
fn options() -> &'static Options {
    static SETTINGS: OnceLock<Options> = OnceLock::new();
    SETTINGS.get_or_init(|| {
        let name = std::env::var("SPUD_I8_PREFILL").unwrap_or_default();
        let int = |key,default| std::env::var(key).ok().and_then(|s| s.parse().ok()).unwrap_or(default);
        Options {
            iq3: matches!(name.as_str(),"iq3"|"mixed"),
            iq4: matches!(name.as_str(),"iq4"|"mixed"|"iq4ahead"),
            ahead4: name=="iq4ahead",
            trace: std::env::var_os("SPUD_I8_TRACE").is_some(),
            min_pairs: int("SPUD_I8_MIN_PAIRS",2048),
            min_tokens: int("SPUD_I8_MIN_TOKENS",128),
            max_tokens: int("SPUD_I8_MAX_TOKENS",8192),
            max_rows: int("SPUD_I8_MAX_ROWS",64),
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gate(
    gpu: &Gpu, enc: Encoding, [gate,up]: [Span;2], x: Span, work: Span, q: Span,
    (n,tokens): (usize,usize), (tiles,pairs): (Span,Span)
) -> Result<bool> {
    let opt=options();
    let nt=tiles.size()/12;
    // Only non-split, monotonic prompt descriptors. Reserve one partial stripe
    // per descriptor. Both temporary arrays die before down consumes q.
    let packed=tokens.div_ceil(16)*64*640;
    let ordered=(n/16+nt)*64*640;
    let candidate = match enc {
        IQ3_XXS if opt.iq3 => Some((1,c"plan_ahead_10_0")),
        IQ3_S if opt.iq3 => Some((2,c"plan_ahead_12_0")),
        IQ4_XS if opt.iq4 && opt.ahead4 => Some((4,c"plan_ahead_7_0")),
        IQ4_XS if opt.iq4 => Some((4,c"plan_header_7_0")),
        _ => None,
    };
    let valid=nt>0 && n>=opt.min_pairs && n<=nt*opt.max_rows.min(64) &&
        (opt.min_tokens..=opt.max_tokens.min(8192)).contains(&tokens) &&
        tokens>=128 && n<=tokens*8 && pairs.size()>=4*n && x.size()>=tokens*8192 &&
        work.size()>=ordered && q.size()>=packed.max(n*1024) &&
        u64::from(work).is_multiple_of(32) && u64::from(q).is_multiple_of(32) &&
        u64::from(x).is_multiple_of(32);
    if opt.trace {
        eprintln!("i8-prefill geometry {enc:?} {tokens} {n} {nt} {ordered} {} {packed} {} {}",
                  work.size(),q.size(),valid && candidate.is_some());
    }
    let Some((flag,kernel))=candidate.filter(|_|valid) else { return Ok(false); };
    static SEEN: AtomicU32 = AtomicU32::new(0);
    if SEEN.fetch_or(flag,Ordering::Relaxed)&flag==0 {
        eprintln!("i8-prefill hit {kernel:?} tokens={tokens} pairs={n} tiles={nt} bytes={ordered}");
    }
    gpu.grid(c"tile_pack_vec","tile_pack_vec",[8,tokens.div_ceil(16)],512,
             &mut [x.into(),q.into(),2048u32.into(),u32::try_from(tokens)?.into()])?;
    gpu.grid(c"order_panels","order_panels",[16,nt],128,
             &mut [q.into(),work.into(),2048u32.into(),u32::try_from(tokens)?.into(),tiles.into(),pairs.into()])?;
    gpu.grid(kernel,kernel.to_str()?,[8,nt],128,
             &mut [gate.into(),up.into(),work.into(),q.into(),2048u32.into(),512u32.into(),
                   u32::try_from(n)?.into(),tiles.into(),0u32.into()])?;
    Ok(true)
}
