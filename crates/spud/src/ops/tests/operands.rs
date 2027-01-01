use super::*;
use spud_format::layout::Encoding::{self, *};

// The upstream MMVQ dots for IQ2_S and IQ3_XXS divide integer partials
// before applying the superblock scale. MMQ applies non-truncated floating
// scales. Reconstruct both independently from the scalar dequantized rows
// and keep the discrepancy against the ordinary FP64 dot visible.
fn dot_iq(row: &[f32], x: &[f32], raw: &[u8], size: usize, enc: Encoding) -> Result<f32> {
    let mut result = 0.;
    for ((w, a), b) in row
        .as_chunks::<256>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0)
        .zip(raw.chunks_exact(size))
    {
        let mut d = [0.];
        spud_reference::quant::block(F16, &b[..2], &mut d)?;
        let d = f64::from(d[0]);
        if d == 0. {
            continue;
        }
        for g in 0..8 {
            let partial = |start: usize, len: usize, scale: f64| {
                (start..start + len)
                    .map(|i| (f64::from(w[i]) / (d * scale)).round() as i32 * a[i] as i32)
                    .sum::<i32>()
            };
            let integer = if enc == IQ2_S {
                let left = i32::from(b[74 + g] & 15);
                let right = i32::from(b[74 + g] >> 4);
                let l = partial(g * 32, 16, (f64::from(left) + 0.5) / 4.);
                let r = partial(g * 32 + 16, 16, (f64::from(right) + 0.5) / 4.);
                (left * l + right * r + (l + r) / 2) / 4
            } else {
                let scale = i32::from(b[69 + 4 * g] >> 4);
                let dot = partial(g * 32, 32, (f64::from(scale) + 0.5) / 2.);
                (scale * dot + dot / 2) / 2
            };
            result += d * f64::from(integer);
        }
    }
    Ok(result as f32)
}

// The ggml K-quant WMMA loader stores both rescaled coefficients
// as half2. Preserve that extra rounding separately from the FP32 oracle.
fn mmq_coefficients(raw: &[u8], size: usize, enc: Encoding) -> Vec<f32> {
    use half::f16;
    let mut table = Vec::new();
    for b in raw.chunks_exact(size) {
        let scale = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let min = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let s = &b[4..16];
        for g in 0..8 {
            let (a, c) = if g < 4 {
                (s[g] & 63, s[g + 4] & 63)
            } else {
                (
                    (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
                    (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
                )
            };
            let d = f16::from_f32(scale * f32::from(a)).to_f32();
            let m = f16::from_f32(min * f32::from(c)).to_f32();
            for j in 0..32 {
                let mut code = (b[size - 128 + (g / 2) * 32 + j] >> (4 * (g % 2))) & 15;
                if enc == Q5_K {
                    code |= ((b[16 + j] >> g) & 1) << 4;
                }
                table.push(d * f32::from(code) - m);
            }
        }
    }
    table
}

// The Q8 operand uses a unit scale per group, so all values and group
// sums are exactly representable. This isolates the native dot products
// from the intentional activation quantization in service.
#[test]
#[ignore = "requires native gfx1201 and the Muse text checkpoint"]
fn native_quantized_rows() -> Result<()> {
    let source = model()?;
    let mut gpu = Gpu::open_dense()?;
    let n = 128usize;
    for key in [
        "blk.1.attn_q.weight",
        "blk.1.attn_output.weight",
        "blk.1.attn_v.weight",
        "blk.1.attn_gate.weight",
        "blk.1.ffn_down.weight",
        "output.weight",
    ] {
        let t = source.tensor(key)?;
        let k = t.dims[0] as usize;
        let mut raw = vec![0u8; t.encoding.bytes(&[k as u64, n as u64])? as usize];
        source.read_range(t.offset, &mut raw)?;
        let mut w = vec![0f32; n * k];
        let (count, size) = t.encoding.block();
        for (b, v) in raw.chunks_exact(size).zip(w.chunks_exact_mut(count)) {
            spud_reference::quant::block(t.encoding, b, v)?;
        }
        let data = gpu.alloc(raw.len())?;
        data.upload(&raw)?;
        let m = Matrix {
            data,
            k,
            n,
            enc: t.encoding,
        };
        let x: Vec<f32> = (0..128 * k)
            .map(|i| {
                if i % 32 == 0 {
                    127.
                } else {
                    ((i * 17 + i / k * 31) % 127) as f32 - 63.
                }
            })
            .collect();
        let input = gpu.alloc(x.len() * 4)?;
        input.upload(&x)?;
        let work = gpu.alloc((128 + 64) * (k / 32) * 36)?;
        let out = gpu.alloc(128 * n * 4)?;
        let mut expected = Vec::new();
        let mut vector = Vec::new();
        let mut tiled = Vec::new();
        let half_weights =
            matches!(t.encoding, Q4_K | Q5_K).then(|| mmq_coefficients(&raw, size, t.encoding));
        for vec in x.chunks_exact(k) {
            for (index, row) in w.chunks_exact(k).enumerate() {
                if vector.len() < 7 * n && matches!(t.encoding, IQ2_S | IQ3_XXS) {
                    let stride = k / count * size;
                    let blocks = &raw[index * stride..(index + 1) * stride];
                    vector.push(dot_iq(row, vec, blocks, size, t.encoding)?);
                }
                if let Some(h) = &half_weights {
                    tiled.push(
                        h[index * k..(index + 1) * k]
                            .iter()
                            .zip(vec)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum::<f64>() as f32,
                    );
                }
                expected.push(
                    row.iter()
                        .zip(vec)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>() as f32,
                );
            }
        }
        for rows in [1, 7, 8, 65, 128] {
            linear::project(
                &gpu,
                m,
                linear::pack(&gpu, m, input, work, rows)?,
                out,
                rows,
            )?;
            let mut got = vec![0f32; n * rows];
            out.read(&mut got)?;
            let full = crate::relative(&expected[..n * rows], &got);
            let e = if rows >= 8 && !tiled.is_empty() {
                crate::relative(&tiled[..n * rows], &got)
            } else if rows < 8 && !vector.is_empty() {
                crate::relative(&vector[..n * rows], &got)
            } else {
                full
            };
            eprintln!("{key} Q8 operands rows={rows} rel={e:.7e} unrounded={full:.7e}");
            ensure!(e <= 1e-5);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires gfx1201"]
fn device_float_projections_preserve_wave_order() -> Result<()> {
    let mut g = Gpu::open_dense()?;
    let (n, rows) = (7, 3);
    for k in [31, 512, 545, 3072] {
        let values = |len| {
            (0..len)
                .map(|i| ((i * 97 % 719) as f32 - 305.) / 59.)
                .collect::<Vec<_>>()
        };
        let x = values(k * rows);
        let source = upload(&mut g, &x)?;
        let out = g.alloc(rows * n * 4)?;
        let mut parts = vec![];
        let mut expected = vec![];
        for enc in [F32, BF16, F16] {
            let mut w = values(k * n);
            let mut raw = Vec::new();
            for v in &mut w {
                match enc {
                    F32 => raw.extend(v.to_le_bytes()),
                    F16 => {
                        let a = half::f16::from_f32(*v);
                        raw.extend(a.to_le_bytes());
                        *v = a.to_f32();
                    }
                    BF16 => {
                        let a = half::bf16::from_f32(*v);
                        raw.extend(a.to_le_bytes());
                        *v = a.to_f32();
                    }
                    _ => unreachable!(),
                }
            }
            let data = g.alloc(raw.len())?;
            data.upload(&raw)?;
            parts.push((Matrix { data, enc, k, n }, g.alloc(rows * n * 4)?));
            let mut reference = vec![];
            for input in x.chunks_exact(k) {
                for row in w.chunks_exact(k) {
                    let mut sum = [0f32; 32];
                    for (i, (&a, &b)) in row.iter().zip(input).enumerate() {
                        sum[i % 32] = a.mul_add(b, sum[i % 32]);
                    }
                    for step in [16, 8, 4, 2, 1] {
                        for i in 0..step {
                            sum[i] += sum[i + step];
                        }
                    }
                    reference.push(sum[0]);
                }
            }
            expected.push(reference);
        }
        linear::project_group(&g, &parts, source, out, rows)?;
        for ((m, y), want) in parts.into_iter().zip(expected) {
            assert_eq!(read(y, rows * n)?, want, "{k} {:?}", m.enc);
        }
    }
    Ok(())
}
