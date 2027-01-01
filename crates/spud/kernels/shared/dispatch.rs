//! Kernel eligibility for contiguous prompt work. This module has no model,
//! profile, layer or prompt identity. Only validated launches enter here.
//! The original kernel remains responsible for unsupported layouts and tails.
use super::Argument;
use std::ffi::CStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Op {
    Q5K,
    Q8,
    Iq3Xxs,
    Iq3S,
    Pack,
    Pairs,
    NormHalf,
    NormInject,
    NormPlain,
    Sparse,
    Causal,
    MixUp,
    MixDown,
    DenseKv,
    ListedKv,
    SplitKv,
    D4Pair,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shape {
    pub op: Op,
    pub k: u32,
    pub rows: u32,
    pub tokens: u32,
}

#[derive(Debug)]
pub(super) struct Rule {
    pub group: &'static str,
    pub symbol: &'static CStr,
    pub op: Op,
    /// Measured (input width, output width). Zero rows denotes packing.
    pub shapes: &'static [(u32, u32)],
    pub range: [u32; 2],
    /// None keeps the original grid. Other tiles cover all rows here.
    pub tile: Option<[u32; 2]>,
    pub full: bool,
    pub threads: usize,
    pub image: usize,
}

impl Rule {
    pub fn accepts(&self, s: Shape) -> bool {
        self.op == s.op
            && (self.range[0]..=self.range[1]).contains(&s.tokens)
            && self.shapes.contains(&(s.k, s.rows))
            && (!self.full
                || self
                    .tile
                    .is_some_and(|[r, t]| s.rows.is_multiple_of(r) && s.tokens.is_multiple_of(t)))
    }
    pub fn grid(&self, s: Shape, original: [usize; 2]) -> [usize; 2] {
        match self.tile {
            None => original,
            Some([rows, tokens]) => [
                s.rows.div_ceil(rows) as usize,
                s.tokens.div_ceil(tokens) as usize,
            ],
        }
    }
}

fn aligned(address: u64, alignment: u64) -> bool {
    address != 0 && address.is_multiple_of(alignment)
}

/// Decode the original ABI. Signatures alone cannot disambiguate a short
/// token panel, a partial row, or a normalization epsilon from a row offset.
#[inline]
pub(super) fn classify(
    name: &CStr,
    [x, y]: [usize; 2],
    threads: usize,
    args: &[Argument],
) -> Option<Shape> {
    use Argument::{Buffer as P, U32 as U};
    use Op::*;
    let sym = name.to_bytes();
    let (op, k, rows, tokens) = match (sym, threads, args) {
        // Unlike a projection, K and R describe head width and KV heads.
        // Only one bank of 16 queries per KV head, no split reductions.
        (
            b"op_attn_128" | b"op_attn_256",
            128,
            [
                P(q),
                P(live),
                P(pending),
                P(out),
                U(first),
                U(window),
                U(1),
                U(n),
                U(h),
                U(kv),
                U(scale),
                U(cap),
            ],
        ) if *kv != 0
            && *h == 16u32.checked_mul(*kv)?
            && x == *kv as usize
            && y == n.div_ceil(4) as usize
            && first.checked_add(*n)? <= 262144
            && *window <= 262144
            && f32::from_bits(*scale).is_finite()
            && f32::from_bits(*cap).is_finite()
            && f32::from_bits(*cap) >= 0.0
            && aligned(*q, 32)
            && aligned(*live, 2)
            && aligned(*pending, 2)
            && aligned(*out, 4) =>
        {
            (
                DenseKv,
                if sym == b"op_attn_128" { 128 } else { 256 },
                *kv,
                *n,
            )
        }
        (
            b"op_sparse_wave_256",
            32,
            [
                P(q),
                P(live),
                P(pending),
                P(ids),
                P(out),
                U(first),
                U(2048),
                U(parts),
                U(n),
                U(h),
                U(kv),
                U(scale),
            ],
        ) if *kv != 0
            && *h == 16u32.checked_mul(*kv)?
            && x == kv.checked_mul(*parts)? as usize
            && y == *n as usize
            && first.checked_add(*n)? <= 262144
            && f32::from_bits(*scale).is_finite()
            && aligned(*ids, 4)
            && aligned(*q, 32)
            && aligned(*live, 2)
            && aligned(*pending, 2)
            && aligned(*out, 4) =>
        {
            if *parts == 1 {
                (ListedKv, 256, *kv, *n)
            } else {
                // The caller supplies one 16-head bank per KV head and the
                // original strided partial layout. Keep its grid and merge.
                // 'first' is the *outer* tile origin, not a slice offset.
                if !(17..=64).contains(n)
                    || *parts != 128 / *n
                    || *kv > 2
                    || *scale != 0.0625_f32.to_bits()
                {
                    return None;
                }
                return Some(Shape {
                    op: SplitKv,
                    k: 256,
                    rows: *kv,
                    tokens: *n,
                });
            }
        }
        // The paired call site checks the full batch and all live ranges
        // before packing. Classify its direct launch for trace accounting.
        (
            b"si8p_short",
            128,
            [
                P(a),
                P(b),
                P(q),
                P(u),
                P(v),
                U(2048),
                U(256),
                U(n),
                U(stride),
            ],
        ) if (9..=128).contains(n)
            && *stride == *n + 64
            && x == 16
            && y == n.div_ceil(64) as usize
            && [*a, *b, *q, *u, *v].into_iter().all(|p| aligned(p, 16)) =>
        {
            return Some(Shape {
                op: D4Pair,
                k: 2048,
                rows: 256,
                tokens: *n,
            });
        }
        (
            b"p16_q5" | b"p16_q5_full" | b"p16_q8" | b"p16_q8_full" | b"p16_q8_4" | b"p16_any_10"
            | b"p16_any_12",
            128 | 256,
            [P(w), P(q), P(out), U(rows), U(k), U(n), U(0)],
        ) => {
            let half = sym == b"p16_q8_4";
            if !aligned(*w, 2)
                || !aligned(*q, 16)
                || !aligned(*out, 4)
                || *rows == 0
                || rows % 64 != 0
                || *k == 0
                || k % 256 != 0
                || x != (*rows / 64) as usize
                || y != n.div_ceil(if half { 256 } else { 512 }) as usize
                || (threads == 128) != half
                || (sym.ends_with(b"_full") && (n % 512 != 0 || *k < 1024))
            {
                return None;
            }
            let op = match sym {
                b"p16_q5" | b"p16_q5_full" => Q5K,
                b"p16_any_10" => Iq3Xxs,
                b"p16_any_12" => Iq3S,
                _ => Q8,
            };
            (op, *k, *rows, *n)
        }
        (b"p16_pack" | b"p16_pack_pairs", 256, [P(src), P(dst), U(pitch), U(k), U(n)])
            if *pitch >= *k
                && pitch % 4 == 0
                && *k > 0
                && k % 256 == 0
                && aligned(*src, 16)
                && aligned(*dst, 16)
                && y == 1
                && x == (*n as usize * *k as usize).div_ceil(2048) =>
        {
            (if sym == b"p16_pack" { Pack } else { Pairs }, *k, 0, *n)
        }
        (b"p16_norm_pack", 256, [P(src), P(gain), P(dst), U(k), U(n), U(_), U(_)])
            if aligned(*src, 16)
                && aligned(*gain, 16)
                && aligned(*dst, 16)
                && *k > 0
                && k % 256 == 0
                && x == *n as usize
                && y == 1 =>
        {
            (NormHalf, *k, 0, *n)
        }
        (
            b"norm_pack_prompt",
            256,
            [
                P(src),
                P(code),
                P(values),
                P(gain),
                P(dst),
                P(pack),
                U(k),
                U(1),
                U(stride),
            ],
        ) if y == 1
            && (192..=959).contains(stride)
            && x == 4 * (*stride as usize - 64)
            && aligned(*src, 16)
            && aligned(*gain, 4)
            && aligned(*dst, 4)
            && aligned(*pack, 4) =>
        {
            let op = if *code == 0 && *values == 0 {
                NormPlain
            } else if aligned(*code, 4) && aligned(*values, 4) {
                NormInject
            } else {
                return None;
            };
            (op, *k, 4, *stride - 64)
        }
        (b"gqa8_tile_fast", 32, [P(q), P(kv), P(pos), U(first), U(dense), P(dst)])
            if x == 2
                && y <= 8192
                && *first != 0
                && *dense as usize == y.min(2051usize.saturating_sub(*first as usize - 1))
                && aligned(*q, 16)
                && aligned(*kv, 2)
                && (*dense as usize == y || aligned(*pos, 4))
                && aligned(*dst, 4) =>
        {
            (if *dense == 0 { Sparse } else { Causal }, 256, 2, y as u32)
        }
        (b"prompt_hc_q8", 256, [P(w), P(q), P(a), P(b), P(c), P(d), U(n)])
            if x == 128
                && y == n.div_ceil(128) as usize
                && (128..=895).contains(n)
                && aligned(*w, 4)
                && aligned(*q, 16)
                && [*a, *b, *c, *d].into_iter().all(|p| aligned(p, 4)) =>
        {
            (MixUp, 256, 8192, *n)
        }
        (b"mmq_q8", 128, [P(w), P(q), P(dst), U(k), U(rows), U(n), U(stride), P(0)])
            if (128..=895).contains(n)
                && *stride == *n + 64
                && x == rows.div_ceil(64) as usize
                && y == n.div_ceil(64) as usize
                && aligned(*w, 4)
                && aligned(*q, 16)
                && aligned(*dst, 4) =>
        {
            (MixDown, *k, *rows, *n)
        }
        _ => return None,
    };
    if tokens < 128 || x == 0 || y == 0 {
        return None;
    }
    Some(Shape {
        op,
        k,
        rows,
        tokens,
    })
}
