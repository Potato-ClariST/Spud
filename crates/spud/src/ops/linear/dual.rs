//! Same-shape SwiGLU pairs. Use the shared projection's original decoder,
//! fall back to independent products when a short tail was not beneficial.
use super::*;

pub(super) fn select(enc: Encoding, tokens: usize) -> Option<(&'static CStr, usize)> {
    use Encoding::*;
    let names = match enc {
        Q4_K => [c"dual_q4_256", c"dual_q4_384", c"dual_q4_512"],
        Q5_K => [c"dual_q5_256", c"dual_q5_384", c"dual_q5_512"],
        Q6_K => [c"dual_q6_256", c"dual_q6_384", c"dual_q6_512"],
        Q8_0 => [c"dual_q8_256", c"dual_q8_384", c"dual_q8_512"],
        IQ4_XS => [c"dual_iq4_256", c"dual_iq4_384", c"dual_iq4_512"],
        IQ3_S if tokens >= 384 => [c"dual_iq3_256", c"dual_iq3_384", c"dual_iq3_512"],
        IQ2_S if tokens >= 384 => [c"dual_iq2s_256", c"dual_iq2s_384", c"dual_iq2s_512"],
        _ => return None,
    };
    Some(match tokens {
        128..=256 => (names[0], 256),
        257..=384 => (names[1], 384),
        385..=8192 if tokens.is_multiple_of(512) || tokens % 512 >= 384 => (names[2], 512),
        _ => return None,
    })
}

#[test]
fn dual_preserves_short_iq_and_unmeasured_tails() {
    use Encoding::*;
    for enc in [Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ2_S, IQ3_S] {
        assert_eq!(select(enc, 384).unwrap().1, 384);
        assert_eq!(select(enc, 2048).unwrap().1, 512);
        assert!(select(enc, 513).is_none());
        assert!(select(enc, 64).is_none());
    }
    assert!(select(IQ3_S, 192).is_none());
    assert!(select(IQ2_S, 192).is_none());
    assert!(select(IQ3_XXS, 512).is_none());
    assert!(select(Q8_K, 512).is_none());
    assert_eq!(select(Q4_K, 192).unwrap().1, 256);
}
