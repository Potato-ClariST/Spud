//! Opt-in experiments. Only the operand ABI, shape and current operation
//! select a specialization. Never reinterpret a captured or windowed launch.
use super::*;
pub(in crate::resident) mod defaults;
use crate::resident::gpu::Argument;
use std::ffi::CStr;

/// Trial verification options remain local to a single request. The
/// adaptive policy never changes an optimizer profile or a subsequent turn.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::resident) struct Verification {
    pub ways: usize,
    pub keep: bool,
    pub stable: bool,
    pub history: u64,
    pub promotion: usize,
    pub debit: bool,
    pub q5: bool,
    pub q6: bool,
    pub fit: bool,
    pub unique: bool,
    pub lru: bool,
    pub span: usize,
}

impl Verification {
    fn selected(long: bool) -> Self {
        Self {
            lru: true,
            keep: true,
            q6: true,
            ways: if long { 0 } else { 32 },
            fit: long,
            stable: long,
            unique: long,
            history: if long { 256 } else { 0 },
            promotion: if long { 128 } else { 0 },
            ..Self::default()
        }
    }
}

#[derive(Default, Debug)]
pub(in crate::resident) struct MatrixTrial {
    pub prompt: crate::resident::gpu::prompt::Schedule,
    pub dot: bool,
    pub bundle: usize,
    pub stream: bool,
    pub compact: bool,
    pub reuse: bool,
    pub rows: bool,
    pub late: bool,
    pub probe: usize,
    pub pair: bool,
    pub dual: bool,
    pub wave: bool,
    pub two: bool,
    pub economy: bool,
    pub overlap: bool,
    pub batch_mib: usize,
    pub read_ways: usize,
    pub pair_wide: bool,
    pub window_budget: usize,
    pub window_formats: bool,
    pub verify: Verification,
    adapt: bool,
    pub seed_empty: bool,
    pub recent: bool,
    pub sticky: bool,
    pub chain: bool,
    pub merge: bool,
    pub sample: bool,
    pub third20: bool,
    pub stage_cache: bool,
    pub draft_core: Option<usize>,
}

impl MatrixTrial {
    pub(in crate::resident) fn begin_verification(
        &mut self,
        enabled: bool,
        long: bool,
    ) -> Option<Verification> {
        if !self.adapt || !enabled {
            return None;
        }
        let next = Verification::selected(long);
        eprintln!("Verification policy {next:?}");
        Some(std::mem::replace(&mut self.verify, next))
    }

    pub(in crate::resident) fn from_env() -> Result<Self> {
        let Some(value) = std::env::var_os("SPUD_BENCH_MATRIX") else {
            return Ok(Self::default());
        };
        let flags = Self::parse(value.to_str().context("invalid matrix trial")?)?;
        eprintln!("Matrix experiment {flags:?}");
        Ok(flags)
    }

    pub(in crate::resident) fn portable_muse() -> Result<Self> {
        Self::parse("dot,compact,rows,late,pair,two,chain,merge,sample,bundle4")
    }

    fn parse(value: &str) -> Result<Self> {
        let mut flags = Self::default();
        for mode in value.split(',') {
            match mode {
                "third20" => flags.third20 = true,
                "stage-cache" => flags.stage_cache = true,
                "core8" | "core16" => {
                    ensure!(flags.draft_core.is_none(), "choose one indexed core");
                    flags.draft_core = Some(mode[4..].parse::<usize>()? * 1024);
                }
                "verify-adapt" => flags.adapt = true,
                "verify-keep" => flags.verify.keep = true,
                "verify-stable" => flags.verify.stable = true,
                "verify-debit" => flags.verify.debit = true,
                "verify-q5" => flags.verify.q5 = true,
                "verify-q6" => flags.verify.q6 = true,
                "move64" | "move128" => {
                    ensure!(flags.verify.promotion == 0, "choose one promotion window");
                    flags.verify.promotion = mode[4..].parse()?;
                }
                "history32" | "history64" | "history256" | "history512" => {
                    ensure!(flags.verify.history == 0, "choose one verification history");
                    flags.verify.history = mode[7..].parse()?;
                }
                "verify-fit" => flags.verify.fit = true,
                "verify-unique" => flags.verify.unique = true,
                "verify-lru" => flags.verify.lru = true,
                "span128" | "span256" | "span512" => {
                    ensure!(flags.verify.span == 0, "choose one refresh interval");
                    flags.verify.span = mode[4..].parse()?;
                }
                "window-formats" => flags.window_formats = true,
                "verify16" | "verify24" | "verify32" => {
                    ensure!(
                        flags.verify.ways == 0,
                        "choose one verification cache width"
                    );
                    flags.verify.ways = mode[6..].parse()?;
                }
                "prompt-attn" | "prompt-state" | "prompt-mix" | "prompt-fast" => {
                    flags.prompt.enable(mode)
                }
                "dot" => flags.dot = true,
                "bundle3" | "bundle4" => {
                    ensure!(flags.bundle == 0, "choose one projection bundle");
                    flags.bundle = mode[6..].parse()?;
                }
                "stream" => flags.stream = true,
                "compact" => {
                    flags.stream = true;
                    flags.compact = true;
                }
                "reuse" => flags.reuse = true,
                "rows" => flags.rows = true,
                "late" => flags.late = true,
                "probe16" | "probe32" => {
                    ensure!(flags.probe == 0, "choose one early refresh");
                    flags.probe = if mode == "probe16" { 16 } else { 32 };
                }
                "pair" => flags.pair = true,
                "dual" => flags.dual = true,
                "wave" => flags.wave = true,
                "two" => flags.two = true,
                "overlap" => flags.overlap = true,
                "recent" => flags.recent = true,
                "seed-empty" => flags.seed_empty = true,
                "pair-wide" => flags.pair_wide = true,
                "window32" | "window40" | "window48" | "window64" => {
                    ensure!(flags.window_budget == 0, "choose one window budget");
                    flags.window_budget = mode[6..].parse()?;
                }
                "sticky" => flags.sticky = true,
                "read4" | "read12" | "read24" | "read32" => {
                    ensure!(flags.read_ways == 0, "choose one read-through capacity");
                    flags.read_ways = mode[4..].parse()?;
                }
                "batch32" | "batch64" | "batch128" => {
                    ensure!(flags.batch_mib == 0, "choose one copy budget");
                    flags.batch_mib = mode[5..].parse()?;
                }
                "chain" => flags.chain = true,
                "merge" => flags.merge = true,
                "sample" => flags.sample = true,
                "economy" => {
                    flags.economy = true;
                    flags.reuse = true;
                }
                _ => bail!("unknown matrix trial {mode}"),
            }
        }
        ensure!(
            !flags.overlap || flags.batch_mib == 0,
            "choose one replica fill mode"
        );
        ensure!(
            !flags.pair_wide || flags.read_ways == 32,
            "pair-wide requires read32"
        );
        ensure!(
            flags.read_ways == 0 || (!flags.overlap && flags.batch_mib == 0 && flags.reuse),
            "single-row read-through requires plain reuse and owns its own fill policy"
        );
        ensure!(
            flags.read_ways != 0 || !(flags.recent || flags.sticky || flags.seed_empty),
            "recency and tag retention require a read-through budget"
        );
        ensure!(
            !flags.verify.stable || flags.verify.keep,
            "stable assignment requires tag carry"
        );
        ensure!(
            !flags.verify.keep || flags.verify.lru,
            "tag retention needs verification LRU"
        );
        ensure!(
            !flags.verify.fit || flags.verify.ways == 0,
            "choose adaptive or fixed width"
        );
        ensure!(
            !flags.adapt || flags.verify == Verification::default(),
            "automatic trial policy excludes manual verification overrides"
        );
        ensure!(
            (!flags.adapt && flags.verify == Verification::default())
                || (flags.read_ways == 0 && flags.window_formats),
            "verification cache widths require window-formats without single-row reads"
        );
        ensure!(
            flags.window_budget == 0
                || flags.adapt
                || flags.verify.lru
                || (flags.recent && flags.read_ways == 32),
            "two banks require a recency policy"
        );
        ensure!(
            !flags.stage_cache
                || (cfg!(feature = "basin-four") && flags.window_formats && flags.read_ways == 0),
            "stage-cache requires basin-four and window-formats without single-row reads"
        );
        Ok(flags)
    }

    fn single(
        &self,
        enc: Encoding,
        [k, n]: [usize; 2],
        pair: bool,
    ) -> Option<(&'static CStr, usize, usize)> {
        if !self.dot
            || k == 0
            || k > u32::MAX as usize
            || !k.is_multiple_of(256)
            || n == 0
            || !n.is_multiple_of(4)
            || n > u32::MAX as usize / (k / 32).max(32)
        {
            return None;
        }
        let name = match (enc, pair) {
            (IQ3_XXS, false) if k >= 16384 => c"sp_iq3_decode_spread_single",
            (IQ3_XXS, _) => c"sp_iq3_decode_native",
            (IQ2_S, false) if k == 6656 && n == 256 => return Some((c"sp_iq2s_split7", n, 224)),
            (IQ2_S, false) if k >= 4096 && n >= 4096 => c"sp_iq2s_direct",
            (IQ3_S, false) if k >= 4096 && n >= 4096 => c"sp_iq3s_direct",
            _ => return None,
        };
        Some((name, n / 4, 128))
    }

    pub(super) fn prompt(&self, enc: Encoding, [k, r]: [usize; 2], tokens: usize) -> Option<Panel> {
        if !self.stream
            || !(128..=8192).contains(&tokens)
            || !k.is_multiple_of(256)
            || !r.is_multiple_of(64)
            || k < 1024
            || r < 64
        {
            return None;
        }
        if enc == IQ2_S && self.two && k >= 4096 && r >= 4096 {
            return Some(Panel {
                bulk: c"iqd_stream_11",
                groups: tokens.div_ceil(512),
                tail: None,
            });
        }
        let names = match enc {
            IQ3_XXS => [
                c"iqd_stream_10",
                c"iqd_c128_10",
                c"iqd_c192_10",
                c"iqd_c256_10",
                c"iqd_c384_10",
            ],
            IQ3_S => [
                c"iqd_stream_12",
                c"iqd_c128_12",
                c"iqd_c192_12",
                c"iqd_c256_12",
                c"iqd_c384_12",
            ],
            _ => return None,
        };
        let rem = tokens % 512;
        let tail =
            if self.compact && k >= 4096 && r >= 4096 && (tokens <= 384 || (r >= 16384 && k < r)) {
                match rem {
                    1..=128 => Some((names[1], 128)),
                    129..=192 => Some((names[2], 128)),
                    193..=256 => Some((names[3], 128)),
                    257..=384 => Some((names[4], 256)),
                    _ => None,
                }
            } else {
                None
            };
        let groups = if tail.is_some() {
            tokens / 512
        } else {
            tokens.div_ceil(512)
        };
        Some(Panel {
            bulk: names[0],
            groups,
            tail,
        })
    }
}

pub(super) struct Panel {
    pub bulk: &'static CStr,
    pub groups: usize,
    pub tail: Option<(&'static CStr, usize)>,
}

/// Callers validate a full native matrix and one contiguous layout-0 Q8_1
/// operand. A second matrix must have exactly the same shape and encoding.
pub(in crate::resident) fn try_row(
    g: &Gpu,
    label: &str,
    (enc, data): (Encoding, Span),
    up: Option<Span>,
    shape: [usize; 2],
    q: Span,
    out: Span,
) -> Result<bool> {
    let Some((name, blocks, threads)) = g.policy.matrix.single(enc, shape, up.is_some()) else {
        return Ok(false);
    };
    if g.window.is_some()
        || g.capturing()
        || !g.packed_iq.is_empty()
        || !(u64::from(q) | u64::from(out)).is_multiple_of(4)
    {
        return Ok(false);
    }
    let [k, n] = shape.map(|v| v as u32);
    if enc == IQ3_XXS {
        let second = up.map_or(Argument::Buffer(0), Into::into);
        g.launch_named(
            name,
            label,
            blocks,
            threads,
            &mut [
                data.into(),
                second,
                q.into(),
                out.into(),
                k.into(),
                98u32.into(),
            ],
        )?;
    } else {
        g.launch_named(
            name,
            label,
            blocks,
            threads,
            &mut [
                data.into(),
                q.into(),
                out.into(),
                k.into(),
                n.into(),
                Argument::U64(0),
                0u32.into(),
            ],
        )?;
    }
    Ok(true)
}

#[test]
fn bounded_panel_and_row_dispatch() {
    let mut t = MatrixTrial::default();
    assert!(t.single(IQ3_XXS, [6656, 19968], true).is_none());
    assert!(t.prompt(IQ3_S, [4096, 6656], 128).is_none());
    t.dot = true;
    t.compact = true;
    t.stream = true;
    for n in 128..=8192 {
        let v = t.prompt(IQ3_XXS, [6656, 19968], n).unwrap();
        if let Some((name, threads)) = v.tail {
            let rem = n - 512 * v.groups;
            assert!((1..=384).contains(&rem));
            assert_eq!(threads, if rem > 256 { 256 } else { 128 });
            assert_eq!(
                name,
                match rem {
                    1..=128 => c"iqd_c128_10",
                    129..=192 => c"iqd_c192_10",
                    193..=256 => c"iqd_c256_10",
                    _ => c"iqd_c384_10",
                }
            );
        } else {
            assert_eq!(v.groups, n.div_ceil(512));
        }
    }
    for shape in [[0, 1024], [4096, 3], [usize::MAX, 256], [65536, 1 << 30]] {
        assert!(t.single(IQ3_XXS, shape, true).is_none());
    }
    assert!(t.single(IQ3_S, [6656, 19968], true).is_none());
    assert!(t.prompt(IQ3_S, [4096, 6655], 128).is_none());
    assert!(t.prompt(IQ3_XXS, [4096, 8192], 127).is_none());
    assert!(t.prompt(IQ4_XS, [4096, 8192], 128).is_none());
}

#[test]
fn adaptive_trials_require_explicit_selection() -> Result<()> {
    let defaults = MatrixTrial::default();
    assert!(!defaults.third20 && !defaults.stage_cache && defaults.draft_core.is_none());
    assert!(MatrixTrial::parse("stage-cache").is_err());
    assert!(MatrixTrial::parse("core8,core16").is_err());
    let p = MatrixTrial::parse("window-formats,move128,third20,core8")?;
    assert!(p.third20 && !p.stage_cache && p.draft_core == Some(8192));
    assert_eq!(p.verify.promotion, 128);
    assert_eq!(
        MatrixTrial::parse("window-formats,stage-cache").is_ok(),
        cfg!(feature = "basin-four")
    );
    Ok(())
}

#[test]
fn verification_is_request_local() {
    let mut p = MatrixTrial {
        adapt: true,
        ..Default::default()
    };
    assert_eq!(p.begin_verification(false, true), None);
    for long in [true, false, true] {
        let prior = p.begin_verification(true, long).unwrap();
        assert_eq!(prior, Verification::default());
        assert_eq!(p.verify.fit, long);
        assert_eq!(p.verify.ways, if long { 0 } else { 32 });
        assert!(!p.verify.q5 && p.verify.q6 && p.verify.keep);
        p.verify = prior;
    }
}

#[test]
fn portable_muse_has_the_requested_matrix_schedule() -> Result<()> {
    let m = MatrixTrial::portable_muse()?;
    assert!(m.dot && m.compact && m.stream && m.rows && m.late && m.pair && m.two);
    assert!(m.chain && m.merge && m.sample && m.bundle == 4);
    assert_eq!(m.verify, Verification::default());
    assert!(!m.adapt && !m.wave && !m.reuse);
    assert!(MatrixTrial::parse("bundle3,bundle4").is_err());
    Ok(())
}
