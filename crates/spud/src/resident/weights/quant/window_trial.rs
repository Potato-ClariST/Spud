//! Private experiment on the gfx1201 Wave32 device already validated by HIP.
//! Requires the trial build and a separate runtime opt-in for each role.
use super::*;
use std::cell::Cell;

#[derive(Default)]
pub(in crate::resident) struct WindowTrial {
    draft: bool,
    verify: bool,
    seen_draft: Cell<bool>,
    seen_verify: Cell<bool>,
}

impl WindowTrial {
    pub(in crate::resident) fn from_env() -> Self {
        Self::new(
            std::env::var("SPUD_BENCH_FP8_WINDOW")
                .as_deref()
                .unwrap_or(""),
        )
    }

    fn new(mode: &str) -> Self {
        Self {
            draft: matches!(mode, "draft" | "both"),
            verify: matches!(mode, "verify" | "both"),
            ..Self::default()
        }
    }

    fn kernel(
        &self,
        draft: bool,
        enc: Encoding,
        [k, r]: [usize; 2],
        n: usize,
    ) -> Option<&'static CStr> {
        if !(if draft { self.draft } else { self.verify })
            || !(2..=8).contains(&n)
            || k < 1024
            || !k.is_multiple_of(256)
            || r < 64
            || !r.is_multiple_of(64)
        {
            return None;
        }
        match enc {
            Q8_0 => Some(c"window_e4_3"),
            Q4_K => Some(c"window_e4_4"),
            IQ4_XS => Some(c"window_e4_7"),
            IQ3_XXS => Some(c"window_e4_10"),
            IQ2_S => Some(c"window_e4_11"),
            IQ3_S => Some(c"window_e4_12"),
            IQ2_XXS => Some(c"window_e4_20"),
            _ => None,
        }
    }
}

impl Matrix {
    // Only row-major Q8_1 blocks may enter here. No allocation or repacking.
    pub(super) fn trial_window(
        &self,
        g: &Gpu,
        x: Span,
        y: Span,
        n: usize,
        draft: bool,
    ) -> Result<bool> {
        let (k, r) = (self.cols, self.rows);
        let policy = &g.policy.window_trial;
        let Some(kernel) = policy.kernel(draft, self.enc, [k, r], n) else {
            return Ok(false);
        };
        ensure!(x.size() >= n * (k / 32) * 36 && y.size() >= n * r * 4);
        ensure!(self.enc.bytes(&[k as u64, r as u64])? <= self.data.size() as u64);
        g.grid(
            kernel,
            &self.label,
            [r / 64, 1],
            128,
            &mut [
                self.data.into(),
                x.into(),
                y.into(),
                u32::try_from(k)?.into(),
                u32::try_from(r)?.into(),
                u32::try_from(n)?.into(),
            ],
        )?;
        let (role, seen) = if draft {
            ("draft", &policy.seen_draft)
        } else {
            ("verify", &policy.seen_verify)
        };
        if !seen.replace(true) {
            eprintln!("WMMA trial dispatch {role} {kernel:?} K={k} R={r} T={n}");
        }
        Ok(true)
    }
}

#[test]
fn trial_requires_explicit_role_and_packed_geometry() {
    let dims = [2048, 6144];
    for (mode, draft, verify) in [
        ("", false, false),
        ("invalid", false, false),
        ("draft", true, false),
        ("verify", false, true),
        ("both", true, true),
    ] {
        let policy = WindowTrial::new(mode);
        for (role, active) in [(true, draft), (false, verify)] {
            assert_eq!(policy.kernel(role, Q4_K, dims, 4).is_some(), active);
            for t in [0, 1, 9, 128] {
                assert!(policy.kernel(role, Q4_K, dims, t).is_none());
            }
            for shape in [[1023, 64], [2048, 63], [1025, 64], [2048, 0]] {
                assert!(policy.kernel(role, Q4_K, shape, 4).is_none());
            }
            assert!(policy.kernel(role, Q6_K, dims, 4).is_none());
        }
    }
}
