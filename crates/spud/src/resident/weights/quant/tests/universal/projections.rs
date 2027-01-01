//! Compare the Qwen layer adapter with the direct operator used by both
//! Muse and Nano. Neither adapter may bypass a compatible projection.
use super::*;
use crate::resident::operators as ops;

fn launches(g: &mut Gpu) -> Result<Vec<String>> {
    let costs = serde_json::to_value(g.diagnostics.submissions.take().unwrap().into_inner())?;
    let mut names = Vec::new();
    for group in costs.as_object().context("missing submissions")?.values() {
        for (name, metric) in group["kernels"].as_object().context("missing kernels")? {
            if name.starts_with("pack_") || name == "p16_pack" {
                continue;
            }
            ensure!(
                metric["launches"] == 1,
                "unexpected launch count for {name}"
            );
            names.push(name.clone());
        }
    }
    names.sort();
    Ok(names)
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_shared_projection_parity() -> Result<()> {
    const K: usize = 2048;
    const R: usize = 512;
    let mut g = Gpu::open()?;
    let work = g.alloc(4 << 20)?;
    g.quant = Some(work);
    let x = g.alloc(K * 128 * 4)?;
    x.upload(&inputs(128, 0.125))?;
    let y = g.alloc(R * 128 * 4)?;
    let out = g.alloc(R * 128 * 4)?;
    #[cfg(feature = "matrix-trial")]
    {
        g.policy.decode = ops::decode::Trial {
            projections: true,
            iq3: true,
            iqs: true,
            narrow: true,
            spread: true,
            stream: true,
            ..Default::default()
        };
        ensure!(ops::dispatch::shared(&g), "shared dispatch was bypassed");
    }
    for enc in FORMATS {
        let (raw, values) = fixture(enc, K, R)?;
        let data = g.alloc(raw.len())?;
        data.upload(&raw)?;
        let source = Store { enc, data, values };
        let direct = ops::Matrix {
            enc,
            data,
            k: K,
            n: R,
        };
        let mut layer = Layer::default();
        let name = "attn_q.weight";
        layer
            .device
            .insert(name.into(), source.matrix(name, &[K, R], Role::Decoder)?);
        let m = &layer.device[name];
        for (rows, half) in [(1, false), (4, false), (128, false), (128, true)] {
            g.policy.prompt16 = half;
            let bytes = rows * R;
            g.diagnostics.submissions = Some(Default::default());
            let packed = ops::linear::pack(&g, direct, x, work, rows)?;
            ops::linear::project(&g, direct, packed, y, rows)?;
            let a = launches(&mut g)?;
            g.diagnostics.submissions = Some(Default::default());
            if rows == 4 && !plain(enc) {
                let operand = m.dense_input(&g, x, K, rows, 0)?;
                m.packed_mv(&g, operand, out, rows)?;
            } else {
                layer.mm(&g, name, x, out, rows)?;
            }
            let b = launches(&mut g)?;
            let (left, right) = (bits(y, bytes)?, bits(out, bytes)?);
            let label = format!("{enc:?} rows={rows} half={half} direct={a:?} layer={b:?}");
            ensure!(!a.is_empty() && !b.is_empty(), "{label}");
            let expected: Vec<_> = left.iter().map(|&v| f32::from_bits(v)).collect();
            ensure!(expected.iter().all(|v| v.is_finite()), "{label}");
            // MMQ activation packing can use a different reference scale
            // group, even when both adapters launch the same matrix kernel.
            let err = check(&label, &expected, &right)?;
            if half && plain(enc) {
                // These producers deliberately supply different operands:
                // direct uses a packed FP16 prompt, the layer keeps raw FP32.
                let layer_name = match enc {
                    F32 => "project_wide_f32",
                    F16 => "project_wide_f16",
                    BF16 => "project_wmma_bf16",
                    _ => unreachable!(),
                };
                let packed_name = ops::dispatch::half_kernels(enc).whole[0].to_str()?;
                ensure!(
                    a.as_slice() == [packed_name] && b.as_slice() == [layer_name],
                    "{label}"
                );
            } else if ops::dispatch::shared(&g) || (!plain(enc) && (half || rows < 8)) {
                ensure!(a == b, "different matrix dispatch: {label}");
                if half || rows < 8 {
                    ensure!(left == right, "different output bits: {label}");
                }
            } else if !plain(enc) && dense_layout(enc, false) != 0 {
                // Default builds retain the two pre-existing MMQ schedules.
                use ops::dispatch::{Schedule, matrix_tile};
                for (names, schedule) in [(&a, Schedule::Whole), (&b, Schedule::Split)] {
                    let (symbol, _) = matrix_tile(enc, [K, R], rows, schedule)?;
                    ensure!(names.as_slice() == [symbol.to_str()?], "{label}");
                }
            }
            #[cfg(feature = "matrix-trial")]
            if enc == IQ3_XXS && rows == 1 {
                ensure!(a.iter().any(|s| s == "sp_iq3_decode_native"), "{label}");
            }
            #[cfg(feature = "matrix-trial")]
            if matches!(enc, IQ3_XXS | IQ3_S) && half {
                ensure!(a.iter().any(|s| s.starts_with("iqd_stream_")), "{label}");
            }
            eprintln!("Shared {label} rel={err:.3e}");
        }
    }
    Ok(())
}
