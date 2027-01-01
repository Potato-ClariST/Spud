use super::*;
use half::f16;
fn half(x: f64) -> f64 {
    f16::from_f64(x).to_f64()
}
fn score(index: usize) -> f64 {
    ((index * 17 % 13) as f64 - 6.) / 4.
}
fn value(index: usize, lane: usize) -> f64 {
    if lane.is_multiple_of(32) {
        127.
    } else {
        ((index + lane * 3) % 101) as f64 - 50.
    }
}
fn row(index: usize, d: usize, key: bool) -> Vec<f32> {
    (0..d)
        .map(|lane| {
            if key {
                if lane % 32 == 0 {
                    127.
                } else if lane == 1 {
                    (4. * score(index)) as f32
                } else {
                    0.
                }
            } else {
                value(index, lane) as f32
            }
        })
        .collect()
}
#[test]
fn row_lengths() {
    for dim in [64, 128, 256, 512] {
        let a = TransformerLayer {
            dim,
            kv: 3,
            heads: 6,
            rotary: dim,
            base: 8192.,
            scale: 1.,
            frequencies: false,
            tied_kv: false,
        };
        assert_eq!(a.row_bytes(), dim / 32 * 34 * 2 * 3);
    }
}
#[test]
#[ignore = "requires gfx1201"]
fn staged_attention_and_rollback() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    for (d, group) in [(64, 4), (128, 16), (256, 2), (512, 16)] {
        let l = TransformerLayer {
            dim: d,
            kv: 1,
            heads: group,
            rotary: d,
            base: 8192.,
            scale: 0.25,
            frequencies: false,
            tied_kv: false,
        };
        let bytes = l.row_bytes();
        for window in [0, 13] {
            let live = g.alloc(if window == 0 {
                40 * bytes
            } else {
                window * bytes
            })?;
            let pending = g.alloc(19 * bytes)?;
            let c = kv::Cache {
                live,
                pending,
                bytes,
                window,
            };
            let table = g.alloc(24)?;
            kv::descriptors(table, &[c])?;
            for (first, rows) in [(0, 19), (19, 7), (26, 1)] {
                let k: Vec<_> = (first..first + rows)
                    .flat_map(|i| row(i, d, true))
                    .collect();
                let v: Vec<_> = (first..first + rows)
                    .flat_map(|i| row(i, d, false))
                    .collect();
                let key = upload(&mut g, &k)?;
                let val = upload(&mut g, &v)?;
                let mut before = vec![0u8; live.size()];
                live.read(&mut before)?;
                c.stage(&g, key, val, rows)?;
                let mut after = before.clone();
                live.read(&mut after)?;
                assert_eq!(before, after);
                let mut q = vec![0.; group * d * rows];
                for h in q.chunks_mut(d) {
                    h[1] = 1.;
                }
                let x = upload(&mut g, &q)?;
                let gate = upload(&mut g, &vec![0.; q.len()])?;
                let work = g.alloc(128 * group * (d + 2) * 4)?;
                let out = g.alloc(q.len() * 4)?;
                let cap = if window == 0 { 0. } else { 2. };
                attn::Attention {
                    layer: l,
                    cache: c,
                    cap,
                    first,
                    rows,
                }
                .run(&g, x, Some(gate), work, out)?;
                let mut expected = vec![];
                let splits = (first + rows)
                    .min(if window == 0 { usize::MAX } else { window })
                    .div_ceil(16);
                let tile = if rows < 4 {
                    1
                } else if d <= 256 {
                    4
                } else {
                    2
                } * 16
                    / group;
                for i in 0..rows {
                    let pos = first + i;
                    let start = if window == 0 {
                        0
                    } else {
                        (pos + 1).saturating_sub(window)
                    };
                    let origin = if window == 0 {
                        0
                    } else {
                        (first + i / tile * tile + 1).saturating_sub(window)
                    };
                    let mut num = vec![0.; d];
                    let mut mass = 0.;
                    let f = |j| {
                        if cap == 0. {
                            score(j)
                        } else {
                            2. * (score(j) / 2.).tanh()
                        }
                    };
                    for p in 0..splits {
                        let group: Vec<_> = (start..=pos)
                            .filter(|&j| ((j - origin) / 16) % splits == p)
                            .collect();
                        // FP16 probabilities are relative to the running maximum
                        // at the time each 16-key tile was consumed.
                        let mut peak = f64::NEG_INFINITY;
                        for strip in group.chunk_by(|a, b| (a - origin) / 16 == (b - origin) / 16) {
                            peak = strip.iter().map(|&j| f(j)).fold(peak, f64::max);
                            for &j in strip {
                                mass += f(j).exp();
                                let w = half((f(j) - peak).exp()) * peak.exp();
                                for (lane, n) in num.iter_mut().enumerate() {
                                    *n += value(j, lane) * w;
                                }
                            }
                        }
                    }
                    for _ in 0..group {
                        expected.extend(num.iter().map(|v| (0.5 * v / mass) as f32));
                    }
                }
                close(out, &expected)
                    .with_context(|| format!("attention d={d} first={first} window={window}"))?;
                kv::commit(&g, table, &[c], first, rows)?;
                live.read(&mut after)?;
                for i in 0..rows {
                    if window > 0 && rows - i > window {
                        continue;
                    }
                    let at = if window == 0 {
                        first + i
                    } else {
                        (first + i) % window
                    };
                    let mut row = vec![0u8; bytes];
                    pending.part(i * bytes, bytes).read(&mut row)?;
                    ensure!(row == after[at * bytes..(at + 1) * bytes]);
                }
                live.upload(&before)?;
                live.read(&mut after)?;
                assert_eq!(before, after);
                kv::commit(&g, table, &[c], first, rows)?;
            }
        }
    }
    Ok(())
}
