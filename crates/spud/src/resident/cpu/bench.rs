use super::*;
use std::time::Instant;

fn fixture(enc: Encoding, count: usize) -> Matrix {
    let block = enc.block().1;
    let mut data = vec![0; block * 4096 * count];
    for (i, b) in data.chunks_exact_mut(block).enumerate() {
        for (j, v) in b.iter_mut().enumerate() {
            *v = (i * 83 + j * 41 + 31 + i / 4096) as u8;
        }
        b[1] = 0x10;
        if enc == Q4_K {
            b[3] = 0x14;
        }
    }
    Matrix {
        overflow: None,
        first: 3,
        encoding: enc,
        data: data.into(),
    }
}

#[test]
#[ignore = "standalone release benchmark on the reference CPU"]
fn bench_host_experts() -> Result<()> {
    assert!(simd());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build()?;
    let gate = fixture(IQ4_XS, 160);
    let up = fixture(IQ4_XS, 160);
    let down = fixture(Q4_K, 160);
    let x: Vec<_> = (0..2048)
        .map(|i| ((i * 19 % 41) as f32 - 20.) / 31.)
        .collect();
    let ids: Vec<_> = (3..163).collect();
    for quantized in [false, true] {
        for n in [1, 3, 5, 8] {
            let mut out = vec![0.; 2048 * ids.len()];
            let mut sweep = || -> Result<()> {
                for (routes, dst) in ids.chunks(n).zip(out.chunks_mut(n * 2048)) {
                    run(&pool, [&gate, &up, &down], routes, &x, dst, quantized)?;
                }
                Ok(())
            };
            for _ in 0..4 {
                sweep()?;
            }
            let mut samples = Vec::new();
            for _ in 0..11 {
                let start = Instant::now();
                sweep()?;
                samples.push(start.elapsed().as_nanos());
            }
            assert!(out.iter().all(|v| v.is_finite()));
            let mut sorted = samples.clone();
            sorted.sort_unstable();
            eprintln!(
                "Q8_K={quantized} {n} routes {:.3} GB/s ns {samples:?}",
                (gate.data.len() + up.data.len() + down.data.len()) as f64 / sorted[5] as f64
            );
        }
    }
    Ok(())
}

// Same weights and input as tests/s2/ggml_dots.cpp. Compare Q8_K with Q8_K.
#[test]
#[ignore = "requires the S8 ggml dot fixture and AVX2"]
fn bench_ggml_dots() -> Result<()> {
    use std::{env, fs, path::PathBuf};
    assert!(simd());
    let dir = PathBuf::from(env::var("SPUD_QUALITY_DIR")?);
    let raw = fs::read(dir.join("ggml-dots.bin"))?;
    assert_eq!(raw.len(), (512 + 2048) * 4);
    let reference: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    for (enc, k, expected) in [
        (IQ4_XS, 2048, &reference[..512]),
        (Q4_K, 512, &reference[512..]),
    ] {
        let x: Vec<_> = (0..k).map(|i| ((i * 19 % 41) as f32 - 20.) / 31.).collect();
        let mut m = fixture(enc, 1);
        for b in m.data.chunks_exact_mut(enc.block().1) {
            b[1] = if enc == Q4_K { 0x20 } else { 0x24 };
            if enc == Q4_K {
                b[3] = 0x28;
            }
        }
        let mut got = vec![0.; expected.len()];
        if k == 2048 {
            m.project(3, &x, Some(&q8::pack::<8>(&x)?), &mut got)?;
        } else {
            m.project(3, &x, Some(&q8::pack::<2>(&x)?), &mut got)?;
        }
        let error = crate::relative(expected, &got);
        eprintln!("{enc:?} vs ggml Q8_K relative L2 {error:.8e}");
        assert!(error <= 1e-5);
    }
    Ok(())
}
