use super::*;
#[cfg(feature = "matrix-trial")]
mod banks;
#[cfg(feature = "matrix-trial")]
mod precision;
use spud_reference::{Model, WeightSource};
fn model() -> Result<Model> {
    Model::open(std::path::Path::new(&std::env::var("SPUD_MUSE")?), true)
}
#[cfg(feature = "matrix-trial")]
mod matrix;
mod operands;
#[cfg(feature = "matrix-trial")]
mod paired;

pub(in crate::resident) mod formats;
fn upload(gpu: &mut Gpu, data: &[f32]) -> Result<Span> {
    let buf = gpu.alloc(data.len() * 4)?;
    buf.upload(data)?;
    Ok(buf)
}
fn read(buf: Span, len: usize) -> Result<Vec<f32>> {
    let mut data = vec![0.; len];
    buf.read(&mut data)?;
    Ok(data)
}
fn close(buf: Span, expected: &[f32]) -> Result<()> {
    let got = read(buf, expected.len())?;
    let e = crate::relative(expected, &got);
    ensure!(e <= 1e-5, "relative L2 {e}");
    Ok(())
}
#[test]
#[ignore = "requires gfx1201"]
fn router_and_wide_ids() -> Result<()> {
    use crate::plan::tiers::Experts;
    let mut g = Gpu::open_dense()?;
    for (count, k) in [(256usize, 8usize), (512, 10), (65536, 16)] {
        let mut scores = vec![-7f32; count];
        for (rank, id) in [0, 255, 256, 511, 65535]
            .iter()
            .copied()
            .filter(|&i| i < count)
            .enumerate()
        {
            scores[id] = 5. - rank as f32;
        }
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(k);
        let x = upload(&mut g, &scores)?;
        let ids = g.alloc(k * 2)?;
        let weights = g.alloc(k * 4)?;
        let tiers = Experts {
            vram_experts: count / 2,
            mapped_experts: count / 4,
            pageable_experts: count / 4,
        };
        if count < 65536 {
            ensure!(tiers.tier(count as u16).is_err());
        }
        for sigmoid in [false, true] {
            let router = moe::Router {
                experts: count,
                top: k,
                sigmoid,
            };
            router.route(&g, x, 1, ids, weights)?;
            let mut actual = vec![0u8; k * 2];
            ids.read(&mut actual)?;
            for (&id, pair) in order.iter().zip(actual.as_chunks::<2>().0) {
                let got = u16::from_le_bytes(*pair);
                ensure!(got as usize == id);
                tiers.tier(got)?;
            }
            let p: Vec<f64> = order
                .iter()
                .map(|&i| {
                    let s = f64::from(scores[i]);
                    if sigmoid {
                        1. / (1. + (-s).exp())
                    } else {
                        s.exp()
                    }
                })
                .collect();
            let z = p.iter().sum::<f64>();
            close(
                weights,
                &p.iter().map(|x| (x / z) as f32).collect::<Vec<_>>(),
            )?;
        }
        scores[count - 1] = f32::NAN;
        x.upload(&scores)?;
        moe::Router {
            experts: count,
            top: k,
            sigmoid: false,
        }
        .route(&g, x, 1, ids, weights)?;
        ensure!(read(weights, k)?.iter().all(|a| a.is_nan()));
    }
    Ok(())
}
mod arithmetic;
mod attention;
mod nemochonk;

#[test]
#[ignore = "requires gfx1201"]
fn masked_routes() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let mask = f32::NEG_INFINITY;
    let x = g.alloc(5 * 4)?;
    let ids = g.alloc(8)?;
    let weights = g.alloc(4 * 4)?;
    for sigmoid in [true, false] {
        let router = moe::Router {
            experts: 5,
            top: 4,
            sigmoid,
        };
        x.upload(&[mask, 2., mask, 2., mask])?;
        router.route(&g, x, 1, ids, weights)?;
        let mut bytes = [0u8; 8];
        ids.read(&mut bytes)?;
        assert_eq!(bytes, [1, 0, 3, 0, 1, 0, 1, 0]);
        close(weights, &[0.5, 0.5, 0., 0.])?;
        for bad in [
            [mask; 5],
            [0., mask, f32::INFINITY, 2., 1.],
            [mask, 1., 2., 3., f32::NAN],
        ] {
            x.upload(&bad)?;
            router.route(&g, x, 1, ids, weights)?;
            ensure!(read(weights, 4)?.iter().all(|a| a.is_nan()));
        }
    }
    Ok(())
}
#[test]
#[ignore = "requires gfx1201"]
fn mixed_expert_bank() -> Result<()> {
    use crate::plan::tiers::Experts;
    use crate::resident::gpu::HostWeights;
    use moe::*;
    let mut g = Gpu::open_dense()?;
    let width = 5;
    let raw: Vec<f32> = (0..width * width * 512)
        .map(|i| {
            if (i / width) % width == i % width {
                1. + (i / (width * width)) as f32 / 512.
            } else {
                0.
            }
        })
        .collect();
    let data = upload(&mut g, &raw[..256 * width * width])?;
    let stride = width * width * 4;
    let mut map = HostWeights::new(128 * stride, true)?;
    let bytes: Vec<_> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
    map.copy_from_slice(&bytes[256 * stride..384 * stride]);
    let stage = g.alloc(stride)?;
    let slab = || ExpertsMatrix {
        tiers: Experts {
            vram_experts: 256,
            mapped_experts: 128,
            pageable_experts: 128,
        },
        shape: Matrix {
            data,
            enc: Encoding::F32,
            k: width,
            n: width,
        },
        mapped: map.device(),
        pageable: &bytes[384 * stride..],
        stage,
    };
    let bank = Bank {
        gate: slab(),
        up: slab(),
        down: slab(),
        gelu: false,
    };
    let router = Router {
        experts: 512,
        top: 10,
        sigmoid: false,
    };
    let mut scores = vec![-20.; 1024];
    let chosen = [0, 255, 256, 511, 2, 57, 411, 280, 63, 112];
    for &id in &chosen {
        scores[id] = 1.;
        scores[512 + id] = 1.;
    }
    let scores = upload(&mut g, &scores)?;
    let v: Vec<_> = (0..2 * width).map(|i| i as f32 / 3. - 1.5).collect();
    let x = upload(&mut g, &v)?;
    let out = g.alloc(v.len() * 4)?;
    let w = Scratch {
        ids: g.alloc(40)?,
        weights: g.alloc(80)?,
        packed: g.alloc(256)?,
        gate: g.alloc(width * 4)?,
        up: g.alloc(width * 4)?,
        branches: g.alloc(20 * width * 4)?,
    };
    bank.execute(&g, &router, scores, x, out, w)?;
    let expected = v
        .iter()
        .map(|&a| {
            chosen
                .iter()
                .map(|&id| {
                    let gain = 1. + id as f64 / 512.;
                    let z = f64::from(a) * gain;
                    gain * z * z / (1. + (-z).exp()) / 10.
                })
                .sum::<f64>() as f32
        })
        .collect::<Vec<_>>();
    close(out, &expected)
}
