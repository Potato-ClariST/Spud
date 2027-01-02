//! Compare both schedules through the same direct projection API. A second
//! model adapter running the same trial cannot serve as the baseline.
use super::*;
use Encoding::*;
use std::collections::BTreeMap;

const EXPERTS: usize = 512;
const TOP: usize = 10;
type Launches = BTreeMap<String, u64>;

fn values(len: usize, mut seed: u32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) * (scale / 2147483648.)
        })
        .collect()
}

fn launches(g: &mut Gpu) -> Result<Launches> {
    let costs = serde_json::to_value(g.diagnostics.submissions.take().unwrap().into_inner())?;
    let mut names = Launches::new();
    for group in costs.as_object().context("missing submissions")?.values() {
        for (symbol, time) in group["kernels"].as_object().context("missing symbols")? {
            *names.entry(symbol.clone()).or_default() +=
                time["launches"].as_u64().context("missing launch count")?;
        }
    }
    ensure!(!names.is_empty(), "no successful HIP submissions");
    Ok(names)
}

struct Routes {
    bias: Span,
    ids: Span,
    weights: Span,
}

impl Routes {
    fn run(&self, g: &Gpu, logits: Span, rows: usize) -> Result<(Vec<u16>, Vec<f32>)> {
        // Nano routes by sigmoid score plus bias, then normalizes the selected weights.
        moe_nc::RouteConfig {
            experts: EXPERTS,
            top: TOP,
            scale: 3.16,
            sigmoid: true,
            norm: true,
            bias_on_logits: false,
        }
        .route(
            g,
            logits,
            Some(self.bias),
            rows,
            self.ids,
            self.weights,
            None,
        )?;
        let mut raw = vec![0u8; rows * TOP * 2];
        self.ids.read(&mut raw)?;
        let ids = raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        Ok((ids, read(self.weights, rows * TOP)?))
    }
}

struct Run {
    output: Vec<Vec<f32>>,
    route: Option<(Vec<u16>, Vec<f32>)>,
    kernels: Launches,
}

struct Group {
    parts: Vec<(Matrix, Span)>,
    input: Span,
    work: Span,
    route: Option<Routes>,
}

impl Group {
    fn new(g: &mut Gpu, k: usize, shapes: &[(Encoding, usize)], max: usize) -> Result<Self> {
        let mut parts = Vec::new();
        for (i, &(enc, n)) in shapes.iter().enumerate() {
            let seed = 991 + i as u32;
            let data = if enc == F32 {
                // Include low mantissa bits that a BF16-only fixture would lose.
                upload(g, &values(k * n, seed, 0.05))?
            } else {
                let (raw, _) = formats::seeded(enc, k, n, seed)?;
                let data = g.alloc(raw.len())?;
                data.upload(&raw)?;
                data
            };
            parts.push((Matrix { enc, k, n, data }, g.alloc(max * n * 4)?));
        }
        let route = if shapes == [(F32, EXPERTS)] {
            Some(Routes {
                bias: upload(g, &values(EXPERTS, 7301, 0.02))?,
                ids: g.alloc(max * TOP * 2)?,
                weights: g.alloc(max * TOP * 4)?,
            })
        } else {
            None
        };
        Ok(Self {
            parts,
            input: upload(g, &values(max * k, 371, 0.5))?,
            work: g.alloc((max * k * 2).max((max + 64) * (k / 32) * 36))?,
            route,
        })
    }

    fn run(&self, g: &mut Gpu, rows: usize, half: bool, on: bool) -> Result<Run> {
        g.policy.prompt16 = half;
        g.policy.decode = if on {
            decode::Trial {
                projections: true,
                iq3: true,
                iqs: true,
                narrow: true,
                spread: true,
                stream: true,
                ..Default::default()
            }
        } else {
            Default::default()
        };
        ensure!(dispatch::shared(g) == on, "unexpected projection policy");
        self.work.clear()?;
        for (m, dst) in &self.parts {
            dst.upload(&vec![f32::NAN; rows * m.n])?;
        }
        if let Some(r) = &self.route {
            r.ids.upload(&vec![0xffu8; rows * TOP * 2])?;
            r.weights.upload(&vec![f32::NAN; rows * TOP])?;
        }
        g.diagnostics.submissions = Some(Default::default());
        if let &[(m, out)] = self.parts.as_slice() {
            let x = linear::pack(g, m, self.input, self.work, rows)?;
            linear::project(g, m, x, out, rows)?;
        } else {
            linear::project_group(g, &self.parts, self.input, self.work, rows)?;
        }
        let route = self
            .route
            .as_ref()
            .map(|r| r.run(g, self.parts[0].1, rows))
            .transpose()?;
        g.sync()?;
        let output = self
            .parts
            .iter()
            .map(|(m, out)| read(*out, rows * m.n))
            .collect::<Result<_>>()?;
        Ok(Run {
            output,
            route,
            kernels: launches(g)?,
        })
    }
}

// Keep checking later shapes when one differs. Reject nonfinite results
// and compare even the sign bit of a zero.
fn compare(label: &str, a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    let mut first = None;
    let mut max = 0f32;
    let mut changed = 0;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if !x.is_finite() || !y.is_finite() || x.to_bits() != y.to_bits() {
            first.get_or_insert((i, x.to_bits(), y.to_bits()));
            max = max.max((x - y).abs());
            changed += 1;
        }
    }
    eprintln!(
        "precision {label} changed={changed}/{} max_abs={max:e} first={first:?}",
        a.len()
    );
    changed
}

fn sweep(
    g: &mut Gpu,
    k: usize,
    shapes: &[(Encoding, usize)],
    cases: &[(usize, bool)],
) -> Result<usize> {
    let group = Group::new(g, k, shapes, cases.iter().map(|c| c.0).max().unwrap())?;
    let mut failed = 0;
    for &(rows, half) in cases {
        let label = format!("K={k} T={rows} prompt16={half} {shapes:?}");
        let a = group
            .run(g, rows, half, false)
            .with_context(|| format!("off {label}"))?;
        let b = group
            .run(g, rows, half, true)
            .with_context(|| format!("on {label}"))?;
        eprintln!("precision {label} off={:?} on={:?}", a.kernels, b.kernels);
        let mut bad = 0;
        // In a mixed Q/K/V group all three projections must share this pack.
        if half
            && rows >= 128
            && (a.kernels.get("p16_pack") != Some(&1) || b.kernels.get("p16_pack") != Some(&1))
        {
            eprintln!("precision {label} expected a single FP16 input pack per arm");
            bad += 1;
        }
        let mut want = |off: &str, on: &str| {
            if !a.kernels.contains_key(off) || !b.kernels.contains_key(on) {
                eprintln!("precision {label} missing launch off={off} on={on}");
                bad += 1;
            }
        };
        for &(enc, n) in shapes {
            match enc {
                F32 | BF16 if half && rows >= 128 => {
                    let name = match (enc, n) {
                        (F32, 4) => "p16_any_0_tail",
                        (F32, _) => "p16_any_0",
                        _ => "p16_any_2",
                    };
                    want(name, name);
                    if n == 72 {
                        want("p16_any_2_tail", "p16_any_2_tail");
                    }
                }
                BF16 if rows < 32 => want("op_float", "project_short_bf16"),
                BF16 => want("op_float", "project_wide_bf16"),
                F32 if rows < 32 => want("op_float", "op_float"),
                F32 => want("op_float", "project_wide_f32"),
                IQ3_S if half && rows >= 128 => want("p16_any_12", "iqd_stream_12"),
                IQ3_XXS if half && rows >= 128 => want("p16_any_10", "iqd_stream_10"),
                IQ3_XXS if rows == 1 => want("mmvq_iq3xxs", "sp_iq3_decode_native"),
                Q8_0 if (8..128).contains(&rows) || (!half && rows == 129) => {
                    want("pack_rows", "pack_rows");
                    want("mmq_q8", "mmq_tile_dense_q8_64");
                }
                Q8_0 if !half && rows == 128 => want("mmq_dense_q8_128", "mmq_dense_q8_128"),
                Q8_0 if half && rows >= 128 => want("p16_q8_4", "p16_q8_4"),
                _ => {}
            }
        }
        if let (Some((ids, weights)), Some((other_ids, other_weights))) = (&a.route, &b.route) {
            want("op_route_biased", "op_route_biased");
            let mismatches = ids
                .iter()
                .zip(other_ids)
                .filter(|&(x, y)| x != y || *x as usize >= EXPERTS)
                .count();
            eprintln!("precision {label} top{TOP} ordered ID mismatches={mismatches}");
            bad += mismatches + compare(&format!("{label} router weights"), weights, other_weights);
        }
        for (i, (left, right)) in a.output.iter().zip(&b.output).enumerate() {
            bad += compare(&format!("{label} projection={i}"), left, right);
        }
        failed += usize::from(bad != 0);
    }
    Ok(failed)
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_projection_precision() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    g.policy.short_iq3 = false;
    let plain = [
        (1, true),
        (4, true),
        (31, true),
        (32, true),
        (127, true),
        (128, true),
        (129, true),
        (128, false),
    ];
    let mut failures = 0;
    // GDP gates, DSA keys/values, indexer and the score-biased 512-way router.
    for shape in [
        (BF16, 24),
        (BF16, 72),
        (BF16, 128),
        (BF16, 256),
        (BF16, 512),
        (F32, 4),
        (F32, 512),
    ] {
        failures += sweep(&mut g, 3072, &[shape], &plain)?;
    }
    failures += sweep(
        &mut g,
        3072,
        &[(Q8_0, 4096), (BF16, 256), (BF16, 256)],
        &plain,
    )?;
    let stream = [
        (1, true),
        (127, true),
        (128, true),
        (129, true),
        (511, true),
        (512, true),
        (513, true),
    ];
    for enc in [IQ3_S, IQ3_XXS] {
        failures += sweep(&mut g, 1536, &[(enc, 3072)], &stream)?;
    }
    failures += sweep(&mut g, 3072, &[(IQ3_S, 9216)], &[(128, true), (129, true)])?;
    let mmq = [
        (7, true),
        (8, true),
        (63, true),
        (64, true),
        (65, true),
        (127, true),
        (128, false),
        (129, false),
    ];
    for (k, n) in [(3072, 768), (768, 3072)] {
        failures += sweep(&mut g, k, &[(Q8_0, n)], &mmq)?;
    }
    ensure!(
        failures == 0,
        "{failures} projection cases failed precision or dispatch checks"
    );
    Ok(())
}

// Reuse the same entry points as the model adapters. Include all possible
// tails of a four-block IQ3 band, short rows and the wide down projection.
#[test]
#[ignore = "requires native gfx1201"]
fn device_shared_iq3_bands() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    g.policy.short_iq3 = false;
    for k in [
        256, 768, 2048, 3072, 6656, 16384, 16640, 16896, 17152, 19968,
    ] {
        let n = 64;
        let group = Group::new(&mut g, k, &[(IQ3_XXS, n); 2], 1)?;
        let (m, dst) = group.parts[0];
        let up = group.parts[1].0;
        let x = linear::pack(&g, m, group.input, group.work, 1)?;
        for pair in [false, true] {
            let mut reference = Vec::new();
            for mode in ["", "band", "band2", "band8", "lut2"] {
                let mut trial = decode::Trial {
                    projections: true,
                    iq3: true,
                    spread: true,
                    ..Default::default()
                };
                let name = if mode.is_empty() || (!pair && k < 16384) {
                    if !pair && k >= 16384 {
                        "spread_single".to_string()
                    } else {
                        "native".to_string()
                    }
                } else {
                    format!("{mode}_{}", if pair { "pair" } else { "single" })
                };
                if !mode.is_empty() {
                    trial.rows(&format!("{mode}_pair,{mode}_single"))?;
                }
                g.policy.decode = trial;
                dst.upload(&vec![f32::NAN; n])?;
                g.diagnostics.submissions = Some(Default::default());
                if pair {
                    ensure!(linear::pair(&g, m, up, x, dst)?);
                } else {
                    linear::project(&g, m, x, dst, 1)?;
                }
                g.sync()?;
                let label = format!("sp_iq3_decode_{name}");
                let kernels = launches(&mut g)?;
                ensure!(kernels.get(&label) == Some(&1), "{label} K={k} {kernels:?}");
                let y = read(dst, n)?;
                if mode.is_empty() {
                    reference = y;
                } else {
                    ensure!(compare(&format!("{label} K={k}"), &reference, &y) == 0);
                }
            }
        }
    }
    Ok(())
}

// The reference uses the original four-row grid. Test the exact packed
// activation and accumulation contract across the prompt MMQ threshold.
#[test]
#[ignore = "requires native gfx1201"]
fn device_shared_panel_verification() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    for (enc, family, k, n) in [
        (IQ3_XXS, "iq3", 256, 68),
        (IQ3_XXS, "iq3", 768, 68),
        (IQ3_XXS, "iq3", 6656, 68),
        (IQ3_XXS, "iq3", 19968, 68),
        (Q5_K, "q5k", 6656, 4100),
        (IQ3_S, "iq3s", 6656, 4100),
        (IQ2_XS, "iq2xs", 4096, 4100),
    ] {
        let group = Group::new(&mut g, k, &[(enc, n)], 9)?;
        let (m, dst) = group.parts[0];
        for rows in 2..=9 {
            g.verifying = true;
            let x = linear::pack(&g, m, group.input, group.work, rows)?;
            ensure!(x.layout == 0);
            g.verifying = false;
            dispatch::vectors(&g, "reference", (m.enc, m.data), [k, n], x.data, dst, rows)?;
            g.sync()?;
            let reference = read(dst, n * rows)?;
            dst.upload(&vec![f32::NAN; n * rows])?;
            g.diagnostics.submissions = Some(Default::default());
            g.verifying = true;
            linear::project(&g, m, x, dst, rows)?;
            g.verifying = false;
            g.sync()?;
            let label = format!("sp_{family}_verify_{rows}");
            let kernels = launches(&mut g)?;
            ensure!(kernels.get(&label) == Some(&1), "{label} K={k} {kernels:?}");
            let result = read(dst, n * rows)?;
            ensure!(compare(&format!("{label} K={k}"), &reference, &result) == 0);
        }
    }
    Ok(())
}
