use super::*;

#[test]
#[ignore = "requires gfx1201"]
fn matrix_split_boundaries() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let heads = 7;
    let k = heads * 128;
    let bytes = k / 32 * 36;
    let gate = upload(
        &mut g,
        &(0..k)
            .map(|i| ((i * 337) % 101) as f32 * 0.03 - 1.)
            .collect::<Vec<_>>(),
    )?;
    let row = g.alloc(k * 4)?;
    let reference = g.alloc(bytes)?;
    let guarded = g.alloc(bytes + 128)?;
    let packed = guarded.part(64, bytes);
    for splits in [32, 33, 63, 64, 65, 97, 126, 127, 128] {
        let values: Vec<_> = (0..heads * splits * 130)
            .map(|i| {
                let x = ((i * 71) % 137) as f32 * 0.04;
                if i % 130 == 1 { x + 0.01 } else { x - 2. }
            })
            .collect();
        let partials = upload(&mut g, &values)?;
        for mask in [None, Some(gate)] {
            g.policy.matrix.rows = false;
            attn::merge(&g, partials, mask, row, splits, heads, 128)?;
            linear::blocks(&g, row, k, k, 1, 0, None, reference)?;
            let mut sentinel = vec![0xa5u8; bytes + 128];
            guarded.upload(&sentinel)?;
            launch!(
                g,
                c"dec_merge_pack128",
                heads,
                128,
                partials,
                ptr(mask),
                packed,
                splits as u32
            );
            let mut result = vec![0u8; bytes + 128];
            guarded.read(&mut result)?;
            reference.read(&mut sentinel[64..64 + bytes])?;
            ensure!(
                result == sentinel,
                "packed merge mismatch at {splits}, mask={}",
                mask.is_some()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201"]
fn matrix_sampling_boundaries() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let work = g.alloc(128 * 20 * 8)?;
    let dst = g.alloc(4)?;
    for n in [32768, 32769, 248320, 262144] {
        let mut data: Vec<_> = (0..n).map(|i| (i % 141) as f32 * 0.04 - 2.).collect();
        for v in data.iter_mut().step_by(3) {
            *v = f32::NEG_INFINITY;
        }
        let src = upload(&mut g, &data)?;
        for top in [2, 20] {
            for uniform in [0., 0.37, 0.9999] {
                let params = sample::Draw {
                    temp: 0.7,
                    top,
                    mass: 0.9,
                    minimum: 0.,
                    uniform,
                };
                g.policy.matrix.sample = false;
                src.upload(&data)?;
                let a = sample::pick(&g, src, work, dst, params)?;
                g.policy.matrix.sample = true;
                src.upload(&data)?;
                ensure!(sample::pick(&g, src, work, dst, params)? == a);
            }
        }
        for bad in [f32::INFINITY, f32::NAN] {
            data[n - 1] = bad;
            src.upload(&data)?;
            ensure!(
                sample::pick(
                    &g,
                    src,
                    work,
                    dst,
                    sample::Draw {
                        top: 20,
                        ..sample::GREEDY
                    }
                )
                .is_err()
            );
        }
    }
    Ok(())
}
