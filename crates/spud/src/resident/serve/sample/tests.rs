#[test]
#[cfg(feature = "hip")]
#[ignore = "requires native gfx1201"]
fn device_top20_matches_sorted_scaled_oracle() -> Result<()> {
    use crate::resident::{Gpu, VOCAB, queue_top20};
    let mut gpu = Gpu::open()?;
    let n = VOCAB as usize;
    let mut logits = row(n * 3, 17, 12.);
    logits[n..2 * n].fill(-0.);
    logits[2 * n..].fill(-1.);
    logits[3 * n - 1] = 3.;
    let src = gpu.alloc(logits.len() * 4)?;
    let dst = gpu.alloc(120 * 4)?;
    let scratch = gpu.alloc(3 * 256 * 160)?;
    for temp in [0.7, 1.3, 0.000001, 2.] {
        src.upload(&logits)?;
        queue_top20(&gpu, src, scratch, dst, 3, n, temp)?;
        let mut result = [0f32; 120];
        dst.read(&mut result)?;
        for (input, output) in logits.chunks_exact(n).zip(result.as_chunks::<40>().0) {
            let pairs = unpack_top20(output);
            assert_eq!(pairs, best_scaled(input, temp, 20));
            for seed in [0, 1, 42, 11111] {
                let s = Sampling {
                    temperature: Some(temp),
                    seed: Some(seed),
                    top_k: Some(20),
                    top_p: Some(0.9),
                    ..Default::default()
                };
                assert_eq!(s.draw(pairs.clone(), 0), s.pick(input.to_vec(), &[]));
            }
        }
    }
    logits[1] = f32::NAN;
    src.upload(&logits)?;
    queue_top20(&gpu, src, scratch, dst, 3, n, 0.7)?;
    let mut invalid = [0f32; 120];
    dst.read(&mut invalid)?;
    assert!(!invalid[0].is_finite());
    for count in [1usize, 19, 20, 41, 1025, 1063, 248320, 262144] {
        let mut data = row(3 * count, 23, 9.);
        data[3 * count - 1] = 999.;
        let src = gpu.alloc(data.len() * 4)?;
        src.upload(&data)?;
        queue_top20(&gpu, src, scratch, dst, 3, count, 0.7)?;
        let mut unchanged = vec![0f32; data.len()];
        src.read(&mut unchanged)?;
        assert!(
            unchanged
                .iter()
                .zip(&data)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        let mut result = [0f32; 120];
        dst.read(&mut result)?;
        for (raw, got) in data.chunks_exact(count).zip(result.as_chunks::<40>().0) {
            let k = count.min(20);
            assert_eq!(unpack_top20(&got[..2 * k]), best_scaled(raw, 0.7, k));
            assert_eq!(unpack_top20(got).len(), k);
            assert!(
                got[2 * k..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|p| p[0] == f32::NEG_INFINITY && p[1].to_bits() == u32::MAX)
            );
        }
        for (i, x) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .enumerate()
        {
            data[(i + 1) * count - 1] = x;
        }
        src.upload(&data)?;
        queue_top20(&gpu, src, scratch, dst, 3, count, 0.7)?;
        dst.read(&mut result)?;
        assert!(
            result
                .as_chunks::<40>()
                .0
                .iter()
                .all(|r| r[0].is_nan() && r[1].to_bits() == u32::MAX)
        );
    }
    for bad in [0, 262145] {
        assert!(queue_top20(&gpu, src, scratch, dst, 1, bad, 1.).is_err());
    }
    assert!(queue_top20(&gpu, src, scratch.part(4, 160), dst, 1, 1, 1.).is_err());
    assert!(queue_top20(&gpu, src, src, dst, 1, 1, 1.).is_err());
    Ok(())
}

#[test]
fn sampling_draw_preserves_parameters_and_seed() {
    let s = Sampling {
        temperature: Some(0.7),
        top_k: Some(20),
        top_p: Some(0.9),
        min_p: Some(0.1),
        seed: Some(42),
        ..Default::default()
    };
    let draw = s.device_draw(3);
    assert_eq!(
        (draw.temp, draw.top, draw.mass, draw.minimum),
        (0.7, 20, 0.9, 0.1)
    );
    assert_eq!(draw.uniform, uniform(42, 3) as f32);
}
#[test]
fn default_sampling_can_be_enabled_without_a_seed() {
    let s = Sampling {
        temperature: Some(0.7),
        ..Default::default()
    };
    s.validate().unwrap();
    assert!(s.pick(vec![0., 1.], &[]) < 2);
}
#[test]
fn omitted_seed_is_per_request() {
    let draw = || {
        serde_json::from_str::<Sampling>(r#"{"temperature":0.7,"seed":null}"#)
            .unwrap()
            .seed
    };
    assert_ne!(draw(), draw());
    assert!(
        serde_json::from_str::<Sampling>("{}")
            .unwrap()
            .plain_greedy()
    );
}

use super::*;
#[test]
fn device_eligible_sampling() {
    let mut s = Sampling::default();
    assert!(s.plain_greedy());
    s.temperature = Some(0.7);
    assert!(!s.plain_greedy());
    s.top_k = Some(1);
    assert!(s.plain_greedy());
    s.frequency_penalty = Some(-0.1);
    assert!(!s.plain_greedy());
    s.frequency_penalty = Some(0.);
    s.presence_penalty = Some(0.5);
    s.temperature = None;
    assert!(!s.plain_greedy());
}

#[test]
fn device_sampling_eligibility_respects_threshold() {
    let base = |top_k, freq, presence| Sampling {
        temperature: Some(0.7),
        top_k,
        top_p: Some(0.9),
        frequency_penalty: freq,
        presence_penalty: presence,
        seed: Some(42),
        ..Default::default()
    };
    assert!(base(Some(20), None, None).device_sampling_eligible());
    assert!(base(Some(GPU_SAMPLING_MAX_TOP_K), None, None).device_sampling_eligible());
    assert!(!base(Some(GPU_SAMPLING_MAX_TOP_K + 1), None, None).device_sampling_eligible());
    assert!(!base(None, None, None).device_sampling_eligible());
    assert!(!base(Some(0), None, None).device_sampling_eligible());
    assert!(!base(Some(20), Some(0.2), None).device_sampling_eligible());
    assert!(!base(Some(20), None, Some(0.2)).device_sampling_eligible());
    assert!(!base(Some(20), Some(0.), Some(-0.1)).device_sampling_eligible());
    assert!(base(Some(20), Some(0.), Some(0.)).device_sampling_eligible());
    assert!(!Sampling::default().device_sampling_eligible());
    assert!(
        !Sampling {
            temperature: Some(0.),
            top_k: Some(20),
            seed: Some(42),
            ..Default::default()
        }
        .device_sampling_eligible()
    );
}

#[test]
fn matched_prefix_preserves_sampling_position_and_penalties() {
    let logits = [0.1, 0.7, 0.5, -0.1, 0.7, 0.4];
    for seed in 0..64 {
        let s = Sampling {
            seed: Some(seed),
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(4),
            presence_penalty: Some(0.2),
            frequency_penalty: Some(0.3),
            ..Default::default()
        };
        let ids = [1, 2, 1, 5];
        for i in 2..=4 {
            assert_eq!(
                s.pick_row(&mut logits.clone(), &ids[..2], &ids[2..i]),
                s.pick(logits.to_vec(), &ids[..i])
            );
        }
    }
}

#[test]
fn host_reference() {
    let p = Sampling {
        temperature: Some(0.7),
        top_k: Some(5),
        top_p: Some(0.81),
        min_p: Some(0.5),
        seed: Some(42),
        ..Default::default()
    };
    let logits = vec![0.1, 0.7, 0.5, -0.1, 0.7, 0.4];
    let mut output = vec![];
    for _ in 0..16 {
        output.push(p.pick(logits.clone(), &output));
    }
    // tests/s10_sampler.cpp calls the pinned C++ chain.
    assert_eq!(output, [1, 1, 1, 2, 1, 4, 2, 4, 1, 4, 1, 5, 2, 5, 4, 2]);
    assert_eq!(Sampling::default().pick(logits.clone(), &[]), 1);
    let penalty = Sampling {
        presence_penalty: Some(0.5),
        ..Default::default()
    };
    assert_eq!(penalty.pick(logits, &[1]), 4);
}

// The previous chain sorted the whole scaled row. Keep it as the oracle.
fn sorted(s: &Sampling, logits: &mut [f32], generated: &[u32], accepted: &[u32]) -> u32 {
    let freq = s.frequency_penalty.unwrap_or(0.);
    let pres = s.presence_penalty.unwrap_or(0.);
    if freq != 0. || pres != 0. {
        let mut counts = std::collections::HashMap::new();
        for &id in generated.iter().chain(accepted) {
            *counts.entry(id).or_insert(0usize) += 1;
        }
        for (id, n) in counts {
            logits[id as usize] -= n as f32 * freq + pres;
        }
    }
    let temp = s.temperature.unwrap_or(0.);
    let k = s.top_k.filter(|&k| k != 0).unwrap_or(1024);
    if temp == 0. || k == 1 {
        return crate::best(logits);
    }
    for x in logits.iter_mut() {
        *x /= temp;
    }
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    let desc = |&a: &usize, &b: &usize| logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b));
    if k < ids.len() {
        ids.select_nth_unstable_by(k, desc);
        ids.truncate(k);
    }
    ids.sort_unstable_by(desc);
    let max = logits[ids[0]];
    let p = s.top_p.unwrap_or(1.);
    if p > 0. && p < 1. {
        let weights = ids.iter().map(|&i| f64::from((logits[i] - max).exp()));
        let sum: f64 = weights.clone().sum();
        let mut mass = 0f32;
        if let Some(i) = weights.into_iter().position(|w| {
            mass += (w / sum) as f32;
            mass >= p
        }) {
            ids.truncate(i + 1);
        }
    }
    if let Some(p) = s.min_p.filter(|&p| p > 0.) {
        let threshold = max + p.ln();
        ids.retain(|&id| logits[id] >= threshold);
    }
    let weight = |&id: &usize| (f64::from(logits[id]) - f64::from(max)).exp();
    let sum: f64 = ids.iter().map(weight).sum();
    let target = uniform(s.seed.unwrap_or(0), generated.len() + accepted.len()) * sum;
    let mut acc = 0.;
    for id in &ids {
        acc += weight(id);
        if acc >= target {
            return *id as u32;
        }
    }
    *ids.last().unwrap() as u32
}

// Few distinct values, each nudged by up to three ULPs, so rows hold
// exact ties and near ties that division can round into new ties.
fn row(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut z = seed;
    let mut next = move || {
        z = z
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        z >> 33
    };
    (0..len)
        .map(|_| {
            let base = (next() % 64) as f32 * 0.25 - 8.;
            let x = if base == 0. && next() % 2 == 0 {
                -0.
            } else {
                base * scale
            };
            let nudge = (next() % 4) as u32;
            if x == 0. {
                x
            } else {
                f32::from_bits(x.to_bits() + nudge)
            }
        })
        .collect()
}

#[test]
fn bounded_candidates_match_a_full_sort() {
    for (len, k) in [
        (6, 4),
        (5000, 2),
        (5000, 20),
        (5000, 1024),
        (3000, 1024),
        (2048, 1024),
    ] {
        for (seed, temp) in [(1, 0.7), (2, 3.), (3, 1.3), (4, 1e-6), (5, 2.)] {
            for scale in [1., 1e33] {
                let logits = row(len, seed, scale);
                let mut scaled = logits.clone();
                for x in &mut scaled {
                    *x /= temp;
                }
                let mut ids: Vec<u32> = (0..len as u32).collect();
                ids.sort_by(|&a, &b| {
                    let (x, y) = (scaled[a as usize], scaled[b as usize]);
                    y.partial_cmp(&x).unwrap().then(a.cmp(&b))
                });
                let want: Vec<_> = ids[..k.min(len)]
                    .iter()
                    .map(|&id| (scaled[id as usize], id))
                    .collect();
                let got = best_scaled(&logits, temp, k);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!((g.0.to_bits(), g.1), (w.0.to_bits(), w.1));
                }
            }
        }
    }
}

#[test]
fn bounded_chain_matches_the_sorted_chain() {
    let mut checked = 0;
    for (n, (top_k, top_p, min_p, temp)) in [
        (Some(20), Some(0.9), Some(0.), 0.7),
        (None, None, None, 1.),
        (Some(2), Some(0.5), None, 1.3),
        (Some(40), Some(1.), Some(0.05), 2.),
        (Some(1024), Some(0.95), Some(0.5), 0.3),
        (Some(5), None, Some(0.1), 1e-6),
    ]
    .into_iter()
    .enumerate()
    {
        for penalty in [0., 0.4, -1.5] {
            let s = Sampling {
                temperature: Some(temp),
                top_k,
                top_p,
                min_p,
                presence_penalty: Some(penalty),
                frequency_penalty: Some(penalty / 2.),
                seed: Some(n as u64 * 7 + 3),
            };
            let logits = row(4096, n as u64 + 11, 1.);
            let history: Vec<u32> = (0..24).map(|i| (i * 167 % 4096) as u32).collect();
            for split in [0, 5, 24] {
                let (generated, accepted) = history.split_at(split);
                let want = sorted(&s, &mut logits.clone(), generated, accepted);
                assert_eq!(s.pick_row(&mut logits.clone(), generated, accepted), want);
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 54);
}

#[test]
#[cfg(feature = "hip")]
#[ignore = "requires gfx1201"]
fn device_sample_parity() -> Result<()> {
    use crate::ops::sample;
    let mut g = crate::resident::Gpu::open_dense()?;
    let mut logits = row(12345, 91, 7.);
    logits[1102] = 11.;
    logits[124] = 11.;
    let x = g.alloc(logits.len() * 4)?;
    let work = g.alloc(16 * 1024 * 8)?;
    let id = g.alloc(4)?;
    for top in [1, 7, 20, 1024] {
        for seed in [0, 7, 42, 123456] {
            let s = Sampling {
                temperature: Some(0.78),
                seed: Some(seed),
                top_k: Some(top),
                top_p: Some(0.94),
                min_p: Some(0.001),
                ..Default::default()
            };
            x.upload(&logits)?;
            assert_eq!(
                sample::pick(&g, x, work, id, s.device_draw(2))?,
                s.pick(logits.clone(), &[1, 2])
            );
        }
    }
    x.upload(&logits)?;
    let s = Sampling {
        frequency_penalty: Some(1.25),
        presence_penalty: Some(0.5),
        ..Default::default()
    };
    let history = [124, 124, 2, 55];
    sample::penalties(&g, x, work, &history, 1.25, 0.5)?;
    assert_eq!(
        sample::pick(&g, x, work, id, s.device_draw(history.len()))?,
        s.pick(logits.clone(), &history)
    );
    let small = x.floats(0, 5);
    let mask = f32::NEG_INFINITY;
    for (row, want) in [
        ([mask, 4., mask, 3., mask], 3),
        ([mask, mask, 4., mask, mask], 2),
    ] {
        for (mass, minimum) in [(1., 0.), (0.95, 0.1)] {
            small.upload(&row)?;
            let draw = sample::Draw {
                temp: 1.,
                top: 32,
                mass,
                minimum,
                uniform: 1.,
            };
            assert_eq!(sample::pick(&g, small, work, id, draw)?, want);
            let mut unchanged = [0f32; 5];
            small.read(&mut unchanged)?;
            assert_eq!(unchanged, row);
        }
    }
    for bad in [
        [mask; 5],
        [mask, 1., f32::INFINITY, 2., mask],
        [0., mask, f32::NAN, 1., 0.],
    ] {
        small.upload(&bad)?;
        ensure!(sample::pick(&g, small, work, id, sample::GREEDY).is_err());
    }
    small.upload(&[f32::MAX, 0., 1., 2., 3.])?;
    ensure!(
        sample::pick(
            &g,
            small,
            work,
            id,
            sample::Draw {
                temp: 1e-6,
                top: 5,
                ..sample::GREEDY
            }
        )
        .is_err()
    );
    logits[7901] = f32::NAN;
    x.upload(&logits)?;
    ensure!(sample::pick(&g, x, work, id, sample::GREEDY).is_err());
    Ok(())
}

#[test]
#[cfg(feature = "hip")]
#[ignore = "requires isolated gfx1201"]
fn device_qwen_sampling_all_k_and_prefixes() -> Result<()> {
    use crate::resident::{DeviceSampler, Gpu, VOCAB};
    let mut g = Gpu::open()?;
    let n = VOCAB as usize;
    let logits = g.alloc(3 * n * 4)?;
    let code = g.alloc(3 * 4)?;
    let scratch = g.alloc(8 << 20)?;
    g.quant = Some(scratch);
    let history = [17u32, 2, 17, 3];
    let data = row(4096, 775, 2.);
    let small = logits.floats(0, data.len());
    for k in 1..=1024 {
        let s = Sampling {
            temperature: Some(0.7),
            top_k: Some(k),
            top_p: Some(0.9),
            min_p: Some(0.01),
            seed: Some(k as u64),
            ..Default::default()
        };
        small.upload(&data)?;
        let draw = s.device_draw(history.len());
        crate::ops::sample::queue_rows(&g, small, scratch, code, 1, draw, [draw.uniform; 8])?;
        let mut got = [0];
        code.read(&mut got)?;
        assert_eq!(got[0], s.pick(data.clone(), &history), "top_k={k}");
    }
    let mut data = row(3 * n, 991, 0.5);
    for chunk in data.chunks_exact_mut(n) {
        chunk[17] = 9.;
        chunk[12] = 8.;
        chunk[3] = 7.;
    }
    for (temp, k, freq, presence) in [
        (0., 1, 0.5, 0.25),
        (0.7, 20, 0., 0.),
        (1., 1024, 1.5, -0.25),
    ] {
        let s = Sampling {
            temperature: Some(temp),
            top_k: Some(k),
            top_p: Some(0.9),
            min_p: Some(0.02),
            frequency_penalty: Some(freq),
            presence_penalty: Some(presence),
            seed: Some(42),
        };
        let params = |position| s.device_draw(position);
        let draw = DeviceSampler {
            params: &params,
            penalties: s.penalties(),
            generated: &history,
        };
        for keep in 0..=2 {
            let mut inputs = [3, 0, 0];
            let mut expected = [0; 3];
            for (i, raw) in data.chunks_exact(n).enumerate() {
                expected[i] = s.pick_row(&mut raw.to_vec(), &history, &inputs[1..1 + i]);
                if i < 2 {
                    inputs[i + 1] = if i < keep {
                        expected[i]
                    } else {
                        (expected[i] + 1) % n as u32
                    };
                }
            }
            for width in 1..=3 {
                logits.upload(&data)?;
                let mut got = [0; 3];
                draw.draw(&g, logits, code, &inputs[..width], &mut got[..width])?;
                assert_eq!(got[..width], expected[..width]);
            }
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            logits.upload(&data)?;
            logits.floats(3 * n - 1, 1).upload(&[invalid])?;
            ensure!(
                draw.draw(&g, logits, code, &[3, 2, 1], &mut [0; 3])
                    .is_err()
            );
        }
    }
    Ok(())
}

#[test]
fn zero_top_p_selects_only_the_best() {
    let sampling: Sampling =
        serde_json::from_str(r#"{"temperature":1,"top_p":0,"seed":3}"#).unwrap();
    let mut ids = vec![(1., 5), (0.9, 3)];
    sampling.truncate(&mut ids);
    assert_eq!(ids, [(1., 5)]);
}

#[test]
#[cfg(feature = "hip")]
#[ignore = "requires gfx1201"]
fn device_verify_sampler_parity() -> Result<()> {
    use crate::ops::sample;
    let mut g = crate::resident::Gpu::open_dense()?;
    let n = 12292;
    let x = g.alloc(n * 9 * 4)?;
    let ids = g.alloc(10 * 4)?;
    let work = g.alloc(512 * 1024)?;
    let mut logits = row(n * 9, 91, 7.);
    for (i, r) in logits.chunks_mut(n).enumerate() {
        r[19 + i] = 9.;
        r[n - 1] = 9.;
        r[700] = f32::NEG_INFINITY;
    }
    x.upload(&logits)?;
    for rows in 2..=9 {
        for top in [1, 7, 20, 21] {
            let draws: Vec<_> = (0..rows)
                .map(|i| sample::Draw {
                    top,
                    uniform: (i as f32 + 0.5) / rows as f32,
                    ..sample::GREEDY
                })
                .collect();
            x.upload(&logits)?;
            let mut expected = vec![u32::MAX; rows + 1];
            for (i, &draw) in draws.iter().enumerate() {
                expected[i + 1] = sample::pick(&g, x.floats(i * n, n), work, ids, draw)?;
            }
            x.upload(&logits)?;
            ids.upload(&[u32::MAX; 10])?;
            sample::verify(&g, x.floats(0, rows * n), work, ids.floats(1, rows), &draws)?;
            let mut got = vec![0u32; rows + 1];
            ids.read(&mut got)?;
            assert_eq!(expected, got, "rows={rows} top={top}");
        }
    }
    Ok(())
}
