//! Exercise the actual runtime symbols as well as the standalone HIP module.
use super::*;
use crate::ops::dispatch::vectors;
use Encoding::*;

fn weights(g: &mut Gpu, enc: Encoding, k: usize, n: usize, seed: u32) -> Result<Matrix> {
    let (sample, _) = formats::seeded(enc, k, 32, seed)?;
    let data = g.alloc(sample.len() * (n / 32))?;
    data.upload(&sample.repeat(n / 32))?;
    Ok(Matrix { data, enc, k, n })
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_native_derived_pairs() -> Result<()> {
    let (k, r, t) = (4096, 16384, 512);
    for enc in [IQ3_S, IQ2_S, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0] {
        let mut g = Gpu::open_dense()?;
        g.policy.prompt16 = true;
        g.policy.matrix.dual = true;
        let a = weights(&mut g, enc, k, r, 89)?;
        let b = weights(&mut g, enc, k, r, 921)?;
        let down = weights(&mut g, Q8_0, r, k, 301)?;
        let input = upload(
            &mut g,
            &(0..k * t)
                .map(|i| ((i * 17 % 73) as f32 - 36.) * 0.0005)
                .collect::<Vec<_>>(),
        )?;
        let pack = g.alloc(k * t * 2)?;
        let first = g.alloc(t * r * 4)?;
        let second = g.alloc(t * r * 4)?;
        let reference = g.alloc(t * r * 2)?;
        let result = g.alloc(k * t * 4)?;
        for count in [192, 384, t] {
            let x = linear::pack(&g, a, input, pack, count)?;
            linear::project(&g, a, x, first, count)?;
            linear::project(&g, b, x, second, count)?;
            let expected = act::pack(&g, down, count, first, second, reference, false)?;
            let Some(actual) = linear::gated16(&g, [a, b, down], x, first)? else {
                ensure!(count == 192 && matches!(enc, IQ2_S | IQ3_S));
                continue;
            };
            let mut lhs = vec![0u32; r * count / 2];
            let mut rhs = vec![0u32; r * count / 2];
            expected.data.read(&mut lhs)?;
            actual.data.read(&mut rhs)?;
            ensure!(
                lhs == rhs
                    && lhs
                        .iter()
                        .all(|&v| v & 0x7c00 != 0x7c00 && (v >> 16) & 0x7c00 != 0x7c00)
                    && lhs.iter().any(|&v| v & 0x7fff7fff != 0),
                "{enc:?} packed mismatch at {count}"
            );
            linear::project(&g, down, expected, result, count)?;
            let left = read(result, count * k)?;
            linear::project(&g, down, actual, result, count)?;
            let right = read(result, count * k)?;
            ensure!(
                left.iter()
                    .zip(right)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
            );
            eprintln!("DUAL {enc:?} {count} {} {}", lhs.len() * 2, left.len());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_wave_schedules() -> Result<()> {
    let k = 2048;
    let mut g = Gpu::open_dense()?;
    let input = upload(
        &mut g,
        &(0..k * 8)
            .map(|i| ((i * 641 % 321) as f32 - 160.) / 127.)
            .collect::<Vec<_>>(),
    )?;
    let packed = g.alloc(k / 32 * 36 * 8)?;
    linear::blocks(&g, input, k, k, 8, 0, None, packed)?;
    let out = g.alloc(12288 * 8 * 4)?;
    for (enc, rows, n) in [
        (IQ1_M, 1, 4096),
        (Q4_0, 1, 4096),
        (Q4_0, 1, 12288),
        (Q4_1, 8, 4096),
        (Q4_1, 8, 12288),
        (TQ1_0, 1, 4096),
        (TQ1_0, 1, 12288),
        (TQ1_0, 4, 4096),
        (TQ1_0, 4, 12288),
        (TQ1_0, 8, 4096),
        (TQ1_0, 8, 12288),
        (TQ2_0, 1, 4096),
        (TQ2_0, 1, 12288),
        (IQ4_XS, 1, 4096),
        (IQ4_XS, 8, 4096),
        (Q6_K, 8, 4096),
        (Q8_K, 4, 4096),
        (Q8_K, 8, 4096),
        (Q6_K, 1, 12288),
        (Q6_K, 8, 12288),
        (Q8_K, 4, 12288),
        (Q8_K, 8, 12288),
        (Q8_K, 1, 12288),
    ] {
        let m = weights(&mut g, enc, k, n, 51)?;
        let pair = rows == 1 && matches!(enc, Q8_K | TQ1_0 | TQ2_0);
        let up = if pair {
            Some(weights(&mut g, enc, k, n, 73)?)
        } else {
            None
        };
        for paired in [false, true] {
            if paired && !pair || !paired && enc == Q8_K && rows == 1 {
                continue;
            }
            let mut expected = vec![];
            for enabled in [false, true] {
                g.policy.matrix.wave = enabled;
                out.clear()?;
                if paired {
                    let x = linear::view(&g, m, packed, rows)?;
                    ensure!(linear::pair(&g, m, up.unwrap(), x, out)?);
                } else {
                    vectors(&g, "wave", (enc, m.data), [k, n], packed, out, rows)?;
                }
                let mut v = vec![0u32; n * rows];
                out.read(&mut v)?;
                ensure!(
                    v.iter().all(|&x| f32::from_bits(x).is_finite())
                        && v.iter().any(|&x| x << 1 != 0)
                );
                if enabled {
                    ensure!(expected == v, "wave mismatch {enc:?} T={rows}");
                    eprintln!("WAVE {enc:?} {rows} {} {paired}", v.len());
                } else {
                    expected = v;
                }
            }
        }
    }
    Ok(())
}
