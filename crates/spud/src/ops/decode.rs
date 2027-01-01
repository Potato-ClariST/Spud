//! Projection and single-row experiments. Opt in once per worker.
//! No model names, prompt properties or optimizer profile changes.
use super::*;
use std::ffi::{CStr, OsStr};

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Trial {
    pub projections: bool,
    pub merge_pack: bool,
    pub residual_pack: bool,
    pub(crate) band_pair: Option<(&'static CStr, usize)>,
    pub(crate) band_single: Option<(&'static CStr, usize)>,
    pub iq3: bool,
    pub iqs: bool,
    pub merge: bool,
    pub position: bool,
    pub norm: bool,
    pub sample: bool,
    pub greedy: bool,
    pub commit: bool,
    pub split_kv: bool,
    pub stream: bool,
    pub narrow: bool,
    pub spread: bool,
}
impl Trial {
    pub fn portable_default() -> bool {
        cfg!(feature = "portable")
            && ["MATRIX", "DECODE", "PROJECTIONS", "ROW", "LATE_KV"]
                .iter()
                .all(|key| std::env::var_os(format!("SPUD_BENCH_{key}")).is_none())
    }

    pub fn from_env(allow_decode: bool) -> Result<Self> {
        if Self::portable_default() {
            return Self::portable_shared();
        }
        let mut t = Self::configured(
            allow_decode,
            std::env::var_os("SPUD_BENCH_DECODE").as_deref(),
            std::env::var_os("SPUD_BENCH_PROJECTIONS").as_deref(),
        )?;
        if t.projections
            && let Some(flags) = std::env::var_os("SPUD_BENCH_ROW")
        {
            t.rows(flags.to_str().context("invalid row flags")?)?;
        }
        if t != Self::default() {
            eprintln!("Decode experiment {t:?}");
        }
        Ok(t)
    }

    fn portable_shared() -> Result<Self> {
        let mut t = Self::configured(false, None, Some(OsStr::new("1")))?;
        t.rows("residual,merge")?;
        Ok(t)
    }

    fn configured(
        allow_decode: bool,
        flags: Option<&OsStr>,
        projections: Option<&OsStr>,
    ) -> Result<Self> {
        let mut t = match flags.filter(|_| allow_decode) {
            Some(v) => Self::parse(v.to_str().context("invalid decode flags")?)?,
            None => Self::default(),
        };
        if projections == Some(OsStr::new("1")) {
            t.projections = true;
            t.iq3 = true;
            t.iqs = true;
            t.narrow = true;
            t.spread = true;
            t.stream = true;
        }
        Ok(t)
    }
    // Optional experiments on native operands. Model families never
    // select a kernel by name. Keep every competing schedule in one binary.
    pub(super) fn rows(&mut self, flags: &str) -> Result<()> {
        for name in flags.split(',') {
            match name {
                "residual" => self.residual_pack = true,
                "merge" => self.merge_pack = true,
                "band_pair" => self.band_pair = Some((c"sp_iq3_decode_band_pair", 128)),
                "band2_pair" => self.band_pair = Some((c"sp_iq3_decode_band2_pair", 128)),
                "lut2_pair" => self.band_pair = Some((c"sp_iq3_decode_lut2_pair", 128)),
                "band8_pair" => self.band_pair = Some((c"sp_iq3_decode_band8_pair", 256)),
                "band_single" => self.band_single = Some((c"sp_iq3_decode_band_single", 128)),
                "band2_single" => self.band_single = Some((c"sp_iq3_decode_band2_single", 128)),
                "lut2_single" => self.band_single = Some((c"sp_iq3_decode_lut2_single", 128)),
                "band8_single" => self.band_single = Some((c"sp_iq3_decode_band8_single", 256)),
                _ => anyhow::bail!("unknown row experiment {name}"),
            }
        }
        Ok(())
    }
    fn parse(flags: &str) -> Result<Self> {
        let mut t = Self::default();
        for name in flags.split(',') {
            match name {
                "iq3" => t.iq3 = true,
                "iqs" => t.iqs = true,
                "merge" => t.merge = true,
                "position" => t.position = true,
                "norm" => t.norm = true,
                "sample" => t.sample = true,
                "greedy" => t.greedy = true,
                "commit" => t.commit = true,
                "split_kv" => t.split_kv = true,
                "stream" => t.stream = true,
                "narrow" => t.narrow = true,
                "spread" => t.spread = true,
                _ => anyhow::bail!("unknown decode experiment {name}"),
            }
        }
        Ok(t)
    }
    pub fn merge_kernel(&self, splits: usize, d: usize, rows: bool) -> &'static CStr {
        match (self.merge || rows, splits, d) {
            (true, 128, 128) => c"dec_merge128",
            (true, 32..=127, 128) => c"dec_merge_tail128",
            _ => c"merge_splits",
        }
    }

    // A window may still contain just one row. Keep its own verifier
    // dispatch, and never reinterpret a transposed weight or captured graph.
    fn native_row(window: bool, capturing: bool, packed: bool, [x, out]: [u64; 2]) -> bool {
        !window && !capturing && !packed && (x | out).is_multiple_of(4)
    }

    // The ordinary grid uses one wave per output. Check both the flattened
    // thread index and the flattened 32-element group index.
    fn projection(
        &self,
        enc: Encoding,
        [k, n]: [usize; 2],
        pair: bool,
    ) -> Option<(&'static CStr, usize, usize)> {
        if k == 0
            || k > u32::MAX as usize
            || !k.is_multiple_of(256)
            || n == 0
            || !n.is_multiple_of(4)
            || n > u32::MAX as usize / (k / 32).max(32)
        {
            return None;
        }
        if self.iq3 && enc == Encoding::IQ3_XXS {
            let variant = if pair {
                self.band_pair
            } else {
                self.band_single
            };
            if let Some((kernel, threads)) = variant
                && n.is_multiple_of(threads / 32)
                && (pair || k >= 16384)
            {
                return Some((kernel, n / (threads / 32), threads));
            }
            let name = if self.spread && !pair && k >= 16384 {
                c"sp_iq3_decode_spread_single"
            } else {
                c"sp_iq3_decode_native"
            };
            return Some((name, n / 4, 128));
        }
        if pair {
            return None;
        }
        if self.narrow && enc == Encoding::IQ2_S && (k, n) == (6656, 256) {
            return Some((c"sp_iq2s_split7", n, 224));
        }
        if !self.iqs || n < 4096 || k < 4096 {
            return None;
        }
        let name = match enc {
            Encoding::IQ2_S => c"sp_iq2s_direct",
            Encoding::IQ3_S => c"sp_iq3s_direct",
            _ => return None,
        };
        Some((name, n / 4, 128))
    }
}

/// Only whole native matrices and one contiguous layout-0 Q8_1 input.
/// The callers validate tensor extents and the optional gate/up pair.
/// Preserve the caller's profiling label and the normal traced launch path.
pub fn project(
    g: &Gpu,
    m: Matrix,
    up: Option<Matrix>,
    x: Span,
    out: Span,
    label: Option<&str>,
) -> Result<bool> {
    let t = &g.policy.decode;
    if !(t.iq3 || t.iqs || t.narrow)
        || !Trial::native_row(
            g.window.is_some(),
            g.capturing(),
            !g.packed_iq.is_empty(),
            [x.into(), out.into()],
        )
    {
        return Ok(false);
    }
    let Some((name, blocks, threads)) = t.projection(m.enc, [m.k, m.n], up.is_some()) else {
        return Ok(false);
    };
    let launch = |args: &mut [Argument]| {
        g.launch_named(
            name,
            label.unwrap_or_else(|| g.label(name)),
            blocks,
            threads,
            args,
        )
    };
    if m.enc == Encoding::IQ3_XXS {
        launch(&mut [
            m.data.into(),
            ptr(up.map(|u| u.data)),
            x.into(),
            out.into(),
            (m.k as u32).into(),
            98u32.into(),
        ])?;
    } else {
        launch(&mut [
            m.data.into(),
            x.into(),
            out.into(),
            (m.k as u32).into(),
            (m.n as u32).into(),
            Argument::U64(0),
            0u32.into(),
        ])?;
    }
    Ok(true)
}

#[test]
fn shared_projection_opt_in_is_independent() {
    let flags = Some(OsStr::new("merge,norm,commit,split_kv,sample"));
    for inactive in [None, Some(OsStr::new("0")), Some(OsStr::new("true"))] {
        assert_eq!(
            Trial::configured(false, flags, inactive).unwrap(),
            Trial::default()
        );
    }
    let enabled = Some(OsStr::new("1"));
    let projections = Trial {
        projections: true,
        ..Trial::parse("iq3,iqs,narrow,spread,stream").unwrap()
    };
    assert_eq!(
        Trial::configured(false, flags, enabled).unwrap(),
        projections
    );
    assert_eq!(Trial::configured(true, None, enabled).unwrap(), projections);
    assert_eq!(
        Trial::configured(true, flags, enabled).unwrap(),
        Trial {
            projections: true,
            ..Trial::parse("merge,norm,commit,split_kv,sample,iq3,iqs,narrow,spread,stream")
                .unwrap()
        }
    );
    assert!(Trial::configured(true, Some(OsStr::new("bad")), enabled).is_err());
}

#[test]
fn single_projection_requires_native_row() {
    assert!(Trial::native_row(false, false, false, [4, 8]));
    assert!(!Trial::native_row(true, false, false, [4, 8]));
    assert!(!Trial::native_row(false, true, false, [4, 8]));
    assert!(!Trial::native_row(false, false, true, [4, 8]));
    assert!(!Trial::native_row(false, false, false, [2, 8]));
    assert!(!Trial::native_row(false, false, false, [4, 6]));
}

#[test]
fn shared_projection_grids_and_fallbacks() {
    use Encoding::*;
    let t = Trial::configured(false, None, Some(OsStr::new("1"))).unwrap();
    for (enc, k, n, pair, name, blocks, threads) in [
        (IQ3_XXS, 2048, 512, false, c"sp_iq3_decode_native", 128, 128),
        (
            IQ3_XXS,
            19968,
            6656,
            true,
            c"sp_iq3_decode_native",
            1664,
            128,
        ),
        (
            IQ3_XXS,
            19968,
            6656,
            false,
            c"sp_iq3_decode_spread_single",
            1664,
            128,
        ),
        (IQ2_S, 6656, 256, false, c"sp_iq2s_split7", 256, 224),
        (IQ2_S, 6656, 4096, false, c"sp_iq2s_direct", 1024, 128),
        (IQ3_S, 4096, 6656, false, c"sp_iq3s_direct", 1664, 128),
    ] {
        assert_eq!(
            t.projection(enc, [k, n], pair),
            Some((name, blocks, threads))
        );
        assert!(Trial::default().projection(enc, [k, n], pair).is_none());
    }
    for (enc, k, n, pair) in [
        (IQ3_XXS, 0, 4096, false),
        (IQ3_XXS, 6656, 0, false),
        (IQ3_XXS, 6656, 4095, false),
        (IQ3_XXS, 6655, 4096, false),
        (IQ3_XXS, 256, 1 << 27, false),
        (IQ3_XXS, 16384, 1 << 23, false),
        (IQ2_S, 6656, 256, true),
        (IQ2_S, 4096, 256, false),
        (IQ2_S, 6656, 4092, false),
        (IQ3_S, 4096, 6656, true),
        (IQ3_S, 3840, 6656, false),
        (IQ2_XS, 4096, 4096, false),
        (Q4_K, 4096, 4096, false),
    ] {
        assert!(t.projection(enc, [k, n], pair).is_none());
    }
}

#[test]
fn decode_opt_in_and_merge_fallback() {
    assert!(Trial::parse("other").is_err());
    let t = Trial::parse("merge,iq3").unwrap();
    assert!(t.iq3 && !t.norm && !t.sample);
    assert_eq!(
        Trial::default().merge_kernel(128, 128, false),
        c"merge_splits"
    );
    for (s, d) in [(31, 128), (129, 128), (128, 64), (64, 256)] {
        assert_eq!(t.merge_kernel(s, d, false), c"merge_splits");
    }
    assert_eq!(t.merge_kernel(32, 128, false), c"dec_merge_tail128");
    assert_eq!(t.merge_kernel(127, 128, false), c"dec_merge_tail128");
    assert_eq!(t.merge_kernel(128, 128, false), c"dec_merge128");
}

#[test]
fn banded_rows_never_round_up_a_grid() {
    let mut t = Trial::parse("iq3,spread").unwrap();
    t.rows("band8_pair,band_single,residual,merge").unwrap();
    assert!(t.residual_pack && t.merge_pack);
    let q = Encoding::IQ3_XXS;
    assert_eq!(
        t.projection(q, [6656, 19968], true),
        Some((c"sp_iq3_decode_band8_pair", 2496, 256))
    );
    assert_eq!(
        t.projection(q, [2048, 12], true),
        Some((c"sp_iq3_decode_native", 3, 128))
    );
    assert_eq!(
        t.projection(q, [19968, 6656], false),
        Some((c"sp_iq3_decode_band_single", 1664, 128))
    );
    assert_eq!(t.projection(q, [19968, 7], true), None);
    assert_eq!(t.projection(Encoding::IQ3_S, [2048, 64], true), None);
    assert!(t.rows("unknown").is_err());
}

#[test]
fn portable_shared_does_not_change_kv_or_sampling() -> Result<()> {
    let shared = Trial::portable_shared()?;
    assert!(shared.projections && shared.residual_pack && shared.merge_pack && shared.stream);
    assert!(
        !shared.norm && !shared.sample && !shared.position && !shared.commit && !shared.split_kv
    );
    Ok(())
}
