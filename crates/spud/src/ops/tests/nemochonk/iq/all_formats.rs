//! Mixed Nano experts on the single, grouped Q8_1 and matrix-unit grids.
use super::*;
use crate::resident::operators::tests::formats::FORMATS;
use Encoding::*;

mod recorded;

const LAT: usize = 768;
const OFFSET: [Encoding; 5] = [Q4_0, Q4_1, Q5_0, Q5_1, IQ1_S];
const MODES: [(usize, bool); 5] = [
    (1, false),
    (2, false),
    (5, false),
    (259, true),
    (259, false),
];

fn pairs(encodings: &[Encoding]) -> impl Iterator<Item = [Encoding; 2]> {
    encodings
        .iter()
        .enumerate()
        .map(move |(i, &up)| [up, encodings[(i + 1) % encodings.len()]])
}

/// Each product comes entirely from the block offset. IQ1_S grid entry
/// 1029 has eight zeroes, so it leaves just the positive or negative delta.
fn offset_block(enc: Encoding, value: f32) -> Vec<u8> {
    let mut b = vec![0; enc.block().1];
    let d = match enc {
        Q4_0 => -value / 8.,
        Q5_0 => -value / 16.,
        Q4_1 | Q5_1 => {
            b[2..4].copy_from_slice(&half::f16::from_f32(value).to_le_bytes());
            0.25
        }
        IQ1_S => {
            b[2..34].fill(5);
            let high = 0x924_u16 | if value < 0. { 0x8000 } else { 0 };
            for h in b[34..].as_chunks_mut::<2>().0 {
                h.copy_from_slice(&high.to_le_bytes());
            }
            8.
        }
        _ => unreachable!(),
    };
    b[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    b
}

#[test]
fn nano_expert_format_pairs_and_scalar_offsets() -> Result<()> {
    // Check all 841 symbol selections on the host. The device sweep takes
    // one cycle with every format appearing once in each direction.
    for up in FORMATS {
        for down in FORMATS {
            moe_nc::Kernels::new(up, down)?;
        }
    }
    for enc in OFFSET {
        for value in [-1., 1.] {
            let mut decoded = vec![0.; enc.block().0];
            spud_reference::quant::block(enc, &offset_block(enc, value), &mut decoded)?;
            assert!(decoded.iter().all(|&v| v == value), "{enc:?} {value}");
        }
    }
    Ok(())
}

fn submitted(g: &mut Gpu) -> Result<Vec<String>> {
    let costs = serde_json::to_value(g.diagnostics.submissions.take().unwrap().take())?;
    Ok(costs
        .as_object()
        .unwrap()
        .values()
        .flat_map(|group| group["kernels"].as_object().unwrap().keys().cloned())
        .collect())
}

fn run(
    g: &mut Gpu,
    case: &Grouped,
    fmt: [Encoding; 2],
    half: bool,
    tiers: (usize, usize),
) -> Result<Vec<f32>> {
    let rows = case.m_rows;
    let verify = rows <= 5;
    // Leave FP16 enabled during verification to catch an accidental switch.
    g.policy.prompt16 = verify || half;
    g.diagnostics.submissions = Some(Default::default());
    let out = case
        .run_as(g, tiers.0, tiers.1, fmt, verify)
        .with_context(|| format!("Nano {fmt:?} rows={rows} half={half} tiers={tiers:?}"))?;
    let kernels = submitted(g)?;
    let family = match (rows, half) {
        (1, _) => "expert_",
        (_, true) => "p16_run_",
        _ => "expert_tile_",
    };
    for side in ["up", "down"] {
        let prefix = format!("{family}{side}");
        let launched = kernels.iter().any(|name| name.starts_with(&prefix));
        ensure!(
            launched,
            "missing {prefix} for {fmt:?} rows={rows} {tiers:?}"
        );
    }
    Ok(out)
}

// Quantize only the two activation boundaries. FP64 products of the decoded
// weights and these values isolate Q8_1 code / scale loss from the separate
// rounding of ds.y, half products and the device's reduction order.
fn q8_even(values: &mut [f64]) {
    let (groups, tail) = values.as_chunks_mut::<32>();
    assert!(tail.is_empty());
    for group in groups {
        let d = group.iter().map(|&v| (v as f32).abs()).fold(0f32, f32::max) / 127.;
        let stored = f64::from(half::f16::from_f32(d));
        for v in group {
            let code = if d > 0. {
                (*v as f32 / d).round_ties_even().clamp(-127., 127.)
            } else {
                0.
            };
            *v = f64::from(code) * stored;
        }
    }
}

#[test]
fn nano_expert_q8_even_rounds_codes_before_scale() {
    let mut x = [0.; 96];
    x[..8].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5]);
    x[32] = 1.;
    // This tie would become a one if the denominator was rounded first.
    x[33] = f64::from(0.5f32 / 127.);
    q8_even(&mut x);
    assert_eq!(&x[..8], &[127., -127., 0., 0., 2., -2., 2., -2.]);
    assert_eq!(x[32], 127. * f64::from(half::f16::from_f32(1. / 127.)));
    assert!(x[33..].iter().all(|&v| v == 0.));
}

fn check_pair(fmt: [Encoding; 2], failures: &mut Vec<String>) -> Result<()> {
    const EXPERTS: usize = 3;
    // The GPU owns all its fixed allocations until drop. Free the
    // entire batch, including both transfer slots, before the next pair.
    let mut g = Gpu::open_dense()?;
    let inter = if matches!(fmt[0], BF16 | Q8_K | IQ1_S) {
        4096
    } else {
        256
    };
    let (up_data, up) = seeded(fmt[0], LAT, EXPERTS * inter, 47)?;
    let (dn_data, down) = seeded(fmt[1], inter, EXPERTS * LAT, 103)?;
    let mut case = Grouped {
        lat: LAT,
        inter,
        e_cnt: EXPERTS,
        top_m: EXPERTS,
        m_rows: 0,
        up_data,
        dn_data,
        x_vec: vec![],
        route_w: vec![],
        id_bytes: vec![],
    };
    let mut rng = 97_u64;
    let mut previous = vec![];
    let mut references = std::collections::BTreeMap::new();
    for (rows, half) in MODES {
        for r in case.m_rows..rows {
            case.x_vec.extend((0..LAT).map(|_| lcg(&mut rng) * 0.02));
            case.route_w.extend([0.5, 0.375, 0.125]);
            for i in 0..EXPERTS {
                case.id_bytes
                    .extend((((r + i) % EXPERTS) as u16).to_le_bytes());
            }
        }
        case.m_rows = rows;
        let direct = run(&mut g, &case, fmt, half, (EXPERTS, 0))?;
        let label = format!("Nano {fmt:?} {LAT}x{inter} rows={rows} half={half}");
        // A pageable slot can cause small mapped sets to be staged.
        // Include a direct mapped read as well as that three-tier path.
        for tiers in [(1, 2), (1, 1)] {
            let split = run(&mut g, &case, fmt, half, tiers)?;
            if !equal(&direct, &split) {
                failures.push(format!("{label} disagrees for tiers={tiers:?}"));
            }
        }
        if rows <= 5 {
            if !equal(&direct[..previous.len()], &previous) {
                failures.push(format!("{label} changed prior verifier output"));
            }
            previous.clone_from(&direct);
        }
        let (mut worst, mut residual) = (0f64, 0f64);
        for r in [0, 1, 2, 3, 4, 255, 256, 258]
            .into_iter()
            .filter(|&r| r < rows)
        {
            let (want, packed) = references.entry(r).or_insert_with(|| {
                (
                    reference(&case, &up, &down, r),
                    reference_with(&case, &up, &down, r, q8_even),
                )
            });
            let got = &direct[r * LAT..][..LAT];
            if got.iter().any(|v| !v.is_finite()) {
                failures.push(format!("{label} row={r} nonfinite"));
                continue;
            }
            let err = rel_l2(got, want);
            if !half {
                let base = want.iter().map(|v| v * v).sum::<f64>();
                let loss = packed
                    .iter()
                    .zip(want.iter())
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>();
                let intrinsic = (loss / base.max(1e-30)).sqrt();
                let q8 = rel_l2(got, packed);
                residual = residual.max(q8);
                eprintln!(
                    "{label} row={r} norm={:e} fp64={err:e} intrinsic_q8={intrinsic:e} vs_q8={q8:e}",
                    base.sqrt()
                );
                if !q8.is_finite() || q8 >= 0.04 {
                    failures.push(format!("{label} row={r} Q8_1 L2={q8:e}"));
                }
            }
            // The packed reference never excuses a missed FP64 threshold.
            if !err.is_finite() || err >= if half { 0.004 } else { 0.04 } {
                failures.push(format!("{label} row={r} FP64 L2={err:e}"));
            }
            worst = worst.max(err);
        }
        eprintln!("{label} max L2={worst:e}");
        if !half {
            eprintln!("{label} max vs Q8_1={residual:e}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn nano_expert_all_formats_and_tiers() -> Result<()> {
    let mut failures = vec![];
    for fmt in pairs(&FORMATS) {
        if let Err(err) = check_pair(fmt, &mut failures) {
            failures.push(format!("{fmt:?} {err:#}"));
        }
    }
    ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn nano_expert_offsets_and_finite_clamp() -> Result<()> {
    const INTER: usize = 256;
    // With up=+1 and down=-1 the exact route is known independently of
    // the GGUF decoder. ±127 gives ±97,536 before ReLU2, beyond FP16.
    let values = [1. / 32., -1. / 32., 127., -127., 0.];
    for fmt in pairs(&OFFSET) {
        let mut g = Gpu::open_dense()?;
        let matrix =
            |enc: Encoding, value| offset_block(enc, value).repeat(LAT * INTER / enc.block().0);
        let mut case = Grouped {
            lat: LAT,
            inter: INTER,
            e_cnt: 1,
            top_m: 1,
            m_rows: 0,
            up_data: matrix(fmt[0], 1.),
            dn_data: matrix(fmt[1], -1.),
            x_vec: vec![],
            route_w: vec![],
            id_bytes: vec![],
        };
        for (rows, half) in MODES {
            for r in case.m_rows..rows {
                case.x_vec
                    .extend(std::iter::repeat_n(values[r % values.len()], LAT));
            }
            case.m_rows = rows;
            case.id_bytes.resize(2 * rows, 0);
            case.route_w.resize(rows, 1.);
            let got = run(&mut g, &case, fmt, half, (1, 0))?;
            for (r, row) in got.as_chunks::<LAT>().0.iter().enumerate() {
                let a = f64::from(values[r % values.len()]) * LAT as f64;
                let want = -(INTER as f64) * (16. * (a.max(0.) / 16.).tanh()).powi(2);
                let err = rel_l2(row, &[want; LAT]);
                ensure!(
                    err < if half { 0.004 } else { 0.04 },
                    "offset {fmt:?} rows={rows} half={half} row={r} got={} want={want} L2={err:e}",
                    row[0]
                );
            }
        }
    }
    Ok(())
}
