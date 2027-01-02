use super::*;
impl Image {
    pub(super) fn encode(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        mut poll: impl FnMut() -> Result<()>,
        mut trace: impl FnMut(&str, &[f32]) -> Result<()>,
    ) -> Result<()> {
        let n = self.w * self.h * 4;
        let pixels = self.pixels();
        let kernel = patch_weights(pack)?;
        let mut x = mul(&pixels, &kernel, 768);
        let bias = read(pack, "v.patch_embd.bias")?;
        let pos = read(pack, "v.position_embd.weight")?;
        for (i, row) in x.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            let (u, v) = self.patch(i);
            let axis = |p: usize, size: usize| {
                let t = 47. * p as f32 / (2 * size - 1) as f32;
                let a = t.floor() as usize;
                (a, (a + 1).min(47), t - a as f32)
            };
            let (l, r, dx) = axis(u, self.w);
            let (t, b, dy) = axis(v, self.h);
            for j in 0..D {
                let at = |x: usize, y: usize| pos[(y * 48 + x) * D + j];
                let lerp = |y| at(l, y) * (1. - dx) + at(r, y) * dx;
                row[j] += bias[j] + lerp(t) * (1. - dy) + lerp(b) * dy;
            }
        }
        trace("inp_pos_emb", &x)?;
        for layer in 0..27 {
            poll()?;
            let name = |op: &str| format!("v.blk.{layer}.{op}");
            let z = norm(pack, &name("ln1"), &x)?;
            let mut qkv = linear(pack, &name("attn_qkv"), &z, D)?;
            let attended = self.attention(&mut qkv);
            add(&mut x, &linear(pack, &name("attn_out"), &attended, D)?);
            let z = norm(pack, &name("ln2"), &x)?;
            let mut hidden = linear(pack, &name("ffn_up"), &z, D)?;
            gelu(&mut hidden);
            add(&mut x, &linear(pack, &name("ffn_down"), &hidden, 4304)?);
            match layer {
                0 => trace("layer_out-0", &x)?,
                26 => trace("layer_out-26", &x)?,
                _ => (),
            }
        }
        poll()?;
        let x = norm(pack, "v.post_ln", &x)?;
        let mut hidden = linear(pack, "mm.0", &x, 4 * D)?;
        gelu(&mut hidden);
        let embedding = linear(pack, "mm.2", &hidden, 4 * D)?;
        ensure!(
            embedding.len() == n / 4 * 2048 && embedding.iter().all(|v| v.is_finite()),
            "invalid vision embedding"
        );
        self.embedding = embedding;
        self.backend = Some(Device::Cpu);
        Ok(())
    }

    pub(super) fn attention(&self, qkv: &mut [f32]) -> Vec<f32> {
        let n = qkv.len() / (3 * D);
        qkv.par_chunks_mut(3 * D).enumerate().for_each(|(i, row)| {
            let (x, y) = self.patch(i);
            for j in 0..H / 2 {
                let p = if j < H / 4 { y } else { x };
                let (s, c) = (p as f32 * 10000f32.powf(-((j % (H / 4)) as f32) / 18.)).sin_cos();
                for head in row[..2 * D].as_chunks_mut::<H>().0 {
                    let (a, b) = (head[j], head[j + H / 2]);
                    head[j] = a * c - b * s;
                    head[j + H / 2] = a * s + b * c;
                }
            }
        });
        // Keep at most 32 query rows of scores per active head.
        let heads: Vec<_> = (0..16)
            .into_par_iter()
            .map(|h| {
                let slice = |part| {
                    qkv.as_chunks::<{ 3 * D }>()
                        .0
                        .iter()
                        .flat_map(|row| {
                            let at = part * D + h * H;
                            row[at..at + H].iter().copied()
                        })
                        .collect::<Vec<f32>>()
                };
                let (q, k, v) = (slice(0usize), slice(1), slice(2));
                let mut result = Vec::with_capacity(n * H);
                for chunk in q.chunks(32 * H) {
                    let mut scores = product(chunk, &k, H, true);
                    for row in scores.chunks_exact_mut(n) {
                        let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.;
                        for a in row.iter_mut() {
                            *a = ((*a - peak) / (H as f32).sqrt()).exp();
                            sum += *a;
                        }
                        for a in row {
                            *a /= sum;
                        }
                    }
                    result.extend(product(&scores, &v, n, false));
                }
                result
            })
            .collect();
        let mut out = vec![0.; n * D];
        for (i, row) in out.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            for (h, dst) in row.as_chunks_mut::<H>().0.iter_mut().enumerate() {
                dst.copy_from_slice(&heads[h][i * H..(i + 1) * H]);
            }
        }
        out
    }
}

pub(super) fn patch_weights(pack: &dyn spud_reference::WeightSource) -> Result<Vec<f32>> {
    // The still image supplies both temporal slices of the 3D patch convolution.
    let mut kernel = read(pack, "v.patch_embd.weight")?;
    add(&mut kernel, &read(pack, "v.patch_embd.weight.1")?);
    Ok(kernel)
}

pub(super) fn read(pack: &dyn spud_reference::WeightSource, name: &str) -> Result<Vec<f32>> {
    let t = pack
        .inventory()
        .tensors
        .iter()
        .find(|t| t.name == name)
        .context("missing vision tensor")?;
    ensure!(
        t.role == Role::Vision && t.layout == Layout::DenseLe,
        "invalid vision layout"
    );
    let mut bytes = vec![0; t.stored_bytes as usize];
    pack.read_range(t.offset, &mut bytes)?;
    Ok(match t.encoding {
        Encoding::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        Encoding::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
            .collect(),
        _ => bail!("expected a BF16 projector with BF16 or F32 tensors"),
    })
}

pub(super) fn product(a: &[f32], b: &[f32], k: usize, transpose: bool) -> Vec<f32> {
    let (m, n) = (a.len() / k, b.len() / k);
    assert_eq!((a.len(), b.len()), (m * k, n * k));
    let mut dst = vec![0.; m * n];
    let (rs, cs) = if transpose {
        (1, k as isize)
    } else {
        (n as isize, 1)
    };
    // SAFETY: a is m*k, b is n*k transposed or k*n contiguous. Every
    // output cell has its own address and the allocation is disjoint.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            rs,
            cs,
            0.,
            dst.as_mut_ptr(),
            n as isize,
            1,
        )
    };
    dst
}

pub(super) fn mul(a: &[f32], weights: &[f32], k: usize) -> Vec<f32> {
    a.par_chunks(64 * k)
        .map(|rows| product(rows, weights, k, true))
        .collect::<Vec<_>>()
        .concat()
}
pub(super) fn add(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
pub(super) fn linear(
    pack: &dyn spud_reference::WeightSource,
    name: &str,
    x: &[f32],
    k: usize,
) -> Result<Vec<f32>> {
    let mut y = mul(x, &read(pack, &format!("{name}.weight"))?, k);
    let bias = read(pack, &format!("{name}.bias"))?;
    for row in y.chunks_exact_mut(bias.len()) {
        add(row, &bias);
    }
    Ok(y)
}
pub(super) fn norm(
    pack: &dyn spud_reference::WeightSource,
    name: &str,
    x: &[f32],
) -> Result<Vec<f32>> {
    let weight = read(pack, &format!("{name}.weight"))?;
    let bias = read(pack, &format!("{name}.bias"))?;
    let mut out = x.to_vec();
    for row in out.as_chunks_mut::<D>().0 {
        let mean = row.iter().sum::<f32>() / D as f32;
        let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / D as f32;
        let scale = (var + 1e-6).sqrt().recip();
        for j in 0..D {
            row[j] = (row[j] - mean) * scale * weight[j] + bias[j];
        }
    }
    Ok(out)
}
pub(super) fn gelu(x: &mut [f32]) {
    x.par_chunks_mut(8192).for_each(|chunk| {
        for a in chunk {
            *a *= 0.5 * (1. + (0.7978846 * (*a + 0.044715 * a.powi(3))).tanh());
        }
    });
}
