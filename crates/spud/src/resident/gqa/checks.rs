//! Independent arithmetic checks for the Qwen4 v1 GQA8 path. Literal layout
//! sizes here are intentional: the oracle must not follow an ABI change.
use super::*;

const FIRST: usize = 2051;
const BATCHES: [usize; 6] = [1, 2, 3, 7, 8, 129];

fn batch(rows: usize) -> Gqa8 {
    Gqa8 {
        format: KvValue::Q8,
        first: FIRST as u32,
        rows,
        dense_rows: 1,
    }
}

// K=1 in one channel of every fourth position. Scaled logits are integral
// multiples of ln 2, so even the WMMA probability operand is exact in FP16.
// V is signed by KV head; the first position has a marker worth 64 extras.
fn expected(tokens: usize, head: usize) -> f64 {
    let count = 2048 + tokens % 4;
    let active = count.div_ceil(4);
    let weight = (2u32 << (head % 3)) as f64;
    let marker = if tokens == FIRST { 64. } else { 0. };
    let sign = if head < 8 { 1. } else { -1. };
    sign * weight * (active as f64 + marker) / (weight * active as f64 + (count - active) as f64)
}

#[test]
fn q8_boundary_scalar_oracle() {
    // Check the closed form against direct natural-exponential attention.
    for tokens in FIRST..=2056 {
        for head in 0..16 {
            let q = 16. * std::f64::consts::LN_2 * (1 + head % 3) as f64;
            let mut sum = 0.;
            let mut mass = 0.;
            for p in tokens / 4 * 4 - 2048..tokens {
                let key = f64::from(p % 4 == 0);
                let value = if p == 0 { 65. } else { key };
                let w = (q * key / 256f64.sqrt()).exp();
                sum += w * if head < 8 { value } else { -value };
                mass += w;
            }
            assert!((sum / mass - expected(tokens, head)).abs() < 1e-12);
        }
    }
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_gqa8_mask_scale_and_nonfinite() -> Result<()> {
    let mut g = Gpu::open()?;
    g.policy.packed_kv = true;
    let n = *BATCHES.last().unwrap();
    let query = g.alloc(n * 8192 * 4)?;
    let mut q = vec![0f32; 8192];
    for (head, pair) in q.as_chunks_mut::<512>().0.iter_mut().enumerate() {
        pair[if head < 8 { 0 } else { 255 }] = 16. * std::f32::consts::LN_2 * (1 + head % 3) as f32;
        pair[256..]
            .iter_mut()
            .skip(1)
            .step_by(2)
            .for_each(|v| *v = 1.);
    }
    query.upload(&q.repeat(n))?;
    let cache = g.alloc((FIRST + n - 1) * 1088)?;
    let mut bytes = vec![0u8; cache.size()];
    for (p, row) in bytes
        .as_chunks_mut::<1088>()
        .0
        .iter_mut()
        .enumerate()
        .step_by(4)
    {
        for block in row.as_chunks_mut::<34>().0 {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // FP16 1
        }
        row[2] = 1; // K0[0]
        row[543] = 1; // K1[255]
        for (i, block) in row[544..].as_chunks_mut::<34>().0.iter_mut().enumerate() {
            let value: i8 = if p == 0 { 65 } else { 1 };
            let code = if i < 8 { value } else { -value };
            block[2..].fill(code as u8);
        }
    }
    cache.upload(&bytes)?;
    let positions = g.alloc((n - 1) * 2052 * 4)?;
    let mut ids = vec![0u32; (n - 1) * 2052];
    // Keep the latest 512 complete pages and the causal tail. Spare words
    // point to the discarded marker, making a missing tail mask observable.
    for (r, row) in ids.as_chunks_mut::<2052>().0.iter_mut().enumerate() {
        let tokens = FIRST + 1 + r;
        let count = 2048 + tokens % 4;
        for (j, id) in row[..count].iter_mut().enumerate() {
            *id = (tokens - count + j) as u32;
        }
    }
    positions.upload(&ids)?;
    let groups = BATCHES
        .iter()
        .map(|&r| r * batch(r).splits(false))
        .max()
        .unwrap();
    let partials = g.alloc(groups * 16 * 264 * 4)?;
    let output = g.alloc(n * 4096 * 4)?;
    let gates = [0.5, 1. / (1. + (-1f64).exp())];
    let run = |g: &Gpu, rows, poisoned| -> Result<()> {
        let mut got = vec![f32::INFINITY; rows * 4096];
        output.upload(&got)?;
        batch(rows).launch(
            g,
            query,
            cache,
            positions,
            partials,
            super::Output::Rows(output),
        )?;
        output.read(&mut got)?;
        for (h, values) in got.as_chunks::<256>().0.iter().enumerate() {
            let want = expected(FIRST + h / 16, h % 16);
            for (d, &x) in values.iter().enumerate() {
                if poisoned && h < 8 {
                    assert!(x.is_nan());
                } else {
                    let target = want * gates[d % 2];
                    ensure!(
                        (f64::from(x) - target).abs() < 2e-6,
                        "rows={rows} head={h} channel={d} got {x} vs {target}"
                    );
                }
            }
        }
        Ok(())
    };
    for rows in BATCHES {
        run(&g, rows, false)?;
    }
    // A NaN in K0 at position zero affects exactly the first eight heads
    // of the last dense row. Sparse rows must mask it, including dead lanes.
    cache.upload(&0x7e00u16.to_le_bytes())?;
    run(&g, 7, true)?;
    run(&g, 8, true)?;
    // Poison only V0 of the discarded marker. A zero probability cannot
    // mask NaNs in the last, partial WMMA tile of a sparse prompt row.
    for block in bytes[544..816].as_chunks_mut::<34>().0 {
        block[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
    }
    cache.upload(&bytes)?;
    run(&g, 3, true)?;
    run(&g, 4, true)?;
    g.policy.prompt16 = true;
    run(&g, n, true)?;
    // Compare all channels after gating and packing, including the poisoned
    // first row and the incomplete 16-token tile at the end.
    let packed = g.alloc(n * 4096 * 2)?;
    super::super::weights::quant::pack16(&g, output, 4096, 4096, n, packed)?;
    let mut expected = vec![0u32; packed.size() / 4];
    packed.read(&mut expected)?;
    output.clear()?;
    let guard = [0xdead_beefu32; 8];
    let tail = output.part(packed.size(), std::mem::size_of_val(&guard));
    tail.upload(&guard)?;
    let run_packed =
        |q, work, out| batch(n).launch(&g, q, cache, positions, work, super::Output::Packed16(out));
    let out = output.part(0, packed.size());
    let err = run_packed(query, partials, output.part(0, packed.size() - 2)).unwrap_err();
    assert!(err.to_string().contains("insufficient GQA8 buffers"));
    let err = run_packed(query, partials.part(16, partials.size() - 16), out).unwrap_err();
    assert!(err.to_string().contains("unaligned packed GQA8 buffers"));
    run_packed(query, partials, out)?;
    let mut actual = vec![0u32; expected.len()];
    out.read(&mut actual)?;
    let mut check = [0u32; 8];
    tail.read(&mut check)?;
    assert_eq!(check, guard);
    ensure!(
        actual == expected,
        "packed GQA8 output differs from merge and pack"
    );
    Ok(())
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_gqa8_merge_order() -> Result<()> {
    let mut g = Gpu::open()?;
    let query = g.alloc(8192 * 4)?;
    let mut q = vec![0f32; 8192];
    q[3 * 512 + 256..3 * 512 + 259].copy_from_slice(&[f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
    query.upload(&q)?;
    let partials = g.alloc(16 * 4 * 264 * 4)?;
    let mut parts = vec![f32::NAN; 16 * 4 * 264]; // padding must not participate
    // After aligning references, contributions are [2^26, 1, -2^26, 2].
    // In FP32 sequential order the 1 is lost and the 2 survives. Pairwise
    // or reverse reduction gives zero. Total mass is 4, default gate is 1/2.
    let big = (1u32 << 26) as f32;
    for (i, part) in parts.as_chunks_mut::<264>().0.iter_mut().enumerate() {
        let split = i % 4;
        let scale = (1 << split) as f32;
        part[..256].fill([big, 1., -big, 2.][split] * scale);
        part[256] = 9. - split as f32;
        part[257] = match (i / 4, split) {
            (1, _) => 0.,
            (2, 2) => f32::NAN,
            _ => scale,
        };
    }
    partials.upload(&parts)?;
    let output = g.alloc(4096 * 4)?;
    merge(&g, query, partials, 4, output, 1)?;
    let mut got = vec![0f32; 4096];
    output.read(&mut got)?;
    for (i, x) in got.into_iter().enumerate() {
        match i {
            256..=767 | 770 => assert!(x.is_nan(), "invalid mass or gate at {i}"),
            768 => assert_eq!(x, 0.5),
            769 => assert_eq!(x, 0.),
            _ => assert_eq!(x, 0.25, "split order at {i}"),
        }
    }
    Ok(())
}
