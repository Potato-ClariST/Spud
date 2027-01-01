//! IQ2_S mixes six native encodings. Exercise each in both directions.
use super::super::formats::seeded;
use super::*;

#[cfg(feature = "matrix-trial")]
mod all_formats;

fn project(weights: &[f32], id: usize, x: &[f64], n: usize) -> Vec<f64> {
    let size = x.len() * n;
    weights[id * size..][..size]
        .chunks_exact(x.len())
        .map(|w| w.iter().zip(x).map(|(&a, &b)| f64::from(a) * b).sum())
        .collect()
}

fn reference(case: &Grouped, up: &[f32], down: &[f32], row: usize) -> Vec<f64> {
    reference_with(case, up, down, row, |_| {})
}

fn reference_with(
    case: &Grouped,
    up: &[f32],
    down: &[f32],
    row: usize,
    activation: impl Fn(&mut [f64]),
) -> Vec<f64> {
    let mut x = case.x_vec[row * case.lat..][..case.lat]
        .iter()
        .copied()
        .map(f64::from)
        .collect::<Vec<_>>();
    activation(&mut x);
    let mut total = vec![0.; case.lat];
    for i in row * case.top_m..(row + 1) * case.top_m {
        let id = u16::from_le_bytes(case.id_bytes[2 * i..][..2].try_into().unwrap()) as usize;
        let mut hidden = project(up, id, &x, case.inter);
        for v in &mut hidden {
            *v = (16. * (v.max(0.) / 16.).tanh()).powi(2);
        }
        activation(&mut hidden);
        for (sum, v) in total.iter_mut().zip(project(down, id, &hidden, case.lat)) {
            *sum += v * f64::from(case.route_w[i]);
        }
    }
    total
}

fn equal(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
}

fn same(left: &[f32], right: &[f32]) {
    assert!(equal(left, right));
}

#[test]
#[ignore = "requires gfx1201 HIP device"]
fn mixed_iq_experts_match_across_tiers_and_verifier_widths() -> Result<()> {
    use Encoding::*;
    let mut g = Gpu::open_dense()?;
    g.policy.prompt16 = true;
    let encodings = [IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ3_XXS];
    for (idx, &enc) in encodings.iter().enumerate() {
        let fmt = [enc, encodings[(idx + 1) % encodings.len()]];
        let (lat, inter, experts) = (768, if enc == IQ2_S { 4096 } else { 256 }, 3);
        let (up_data, up) = seeded(fmt[0], lat, experts * inter, 47)?;
        let (dn_data, down) = seeded(fmt[1], inter, experts * lat, 103)?;
        let mut rng = 97_u64;
        let mut case = Grouped {
            lat,
            inter,
            e_cnt: experts,
            top_m: experts,
            m_rows: 0,
            up_data,
            dn_data,
            x_vec: vec![],
            route_w: vec![],
            id_bytes: vec![],
        };
        let mut previous = Vec::new();
        // Every row sees VRAM, mapped and pageable weights. Rotate the
        // output rank, keep a nonuniform mix and cross the 256-slot seam.
        for rows in [1, 2, 5, 259] {
            for r in case.m_rows..rows {
                case.x_vec.extend((0..lat).map(|_| lcg(&mut rng) * 0.02));
                case.route_w.extend([0.5, 0.375, 0.125]);
                for i in 0..experts {
                    case.id_bytes
                        .extend((((r + i) % experts) as u16).to_le_bytes());
                }
            }
            case.m_rows = rows;
            let verify = rows < 128;
            let observed = case.run_as(&mut g, 1, 1, fmt, verify)?;
            let direct = case.run_as(&mut g, experts, 0, fmt, verify)?;
            same(&observed, &direct);
            if verify {
                same(&observed[..previous.len()], &previous);
                previous = observed.clone();
            }
            if rows == 2 || rows == 5 {
                continue;
            }
            let mut got = Vec::new();
            let mut want = Vec::new();
            for r in [0, 255, 256, 258].into_iter().filter(|&r| r < rows) {
                got.extend_from_slice(&observed[r * lat..][..lat]);
                want.extend(reference(&case, &up, &down, r));
            }
            let err = rel_l2(&got, &want);
            eprintln!("Nano {fmt:?} rows={rows} relative L2 {err:e}");
            assert!(err < if verify { 0.04 } else { 0.004 });
        }
    }
    Ok(())
}
