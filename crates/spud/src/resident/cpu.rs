//! UD host experts. Restore contiguous encoded blocks at load time, keeping
//! every packed bit. Decode 8 weights per AVX2 vector on supported hosts.
use anyhow::Result;
use rayon::prelude::*;
use spud_format::layout::Encoding::{self, IQ4_XS, Q4_K};
use spud_reference::quant;
use std::arch::x86_64::*;
mod avx2;
#[cfg(test)]
mod bench;
mod q8;

pub struct Matrix {
    pub first: usize,
    pub encoding: Encoding,
    pub data: super::gpu::HostWeights,
    pub overflow: Option<super::gpu::HostWeights>,
}

fn uses_q8(enc: Encoding) -> bool {
    matches!(enc, IQ4_XS | Q4_K)
}

impl Matrix {
    pub fn host_bytes(&self) -> usize {
        self.data.len() + self.overflow.as_ref().map_or(0, |v| v.len())
    }

    /// All tier boundaries fall between whole expert rows. Never construct
    /// a slice spanning two unrelated host allocations.
    pub fn range(&self, start: usize, len: usize) -> Result<&[u8]> {
        let end = start
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("expert offset overflow"))?;
        if end <= self.data.len() {
            return Ok(&self.data[start..end]);
        }
        let offset = self.data.len();
        anyhow::ensure!(
            start >= offset && end <= self.host_bytes(),
            "expert slice crosses tier boundary"
        );
        self.overflow
            .as_deref()
            .and_then(|bytes| bytes.get(start - offset..end - offset))
            .ok_or_else(|| anyhow::anyhow!("missing pageable rows"))
    }

    fn project(
        &self,
        id: usize,
        x: &[f32],
        packed: Option<&[q8::Block]>,
        y: &mut [f32],
    ) -> Result<()> {
        assert!(x.len().is_multiple_of(256) && !x.is_empty());
        let stride = self.encoding.bytes(&[x.len() as u64])? as usize;
        let size = stride * y.len();
        let start = (id - self.first) * size;
        let data = self.range(start, size)?;
        if simd() && uses_q8(self.encoding) {
            // Give the pool work even for a single routed expert. A task
            // owns whole rows, including the complete reduction.
            let rows = y.len().div_ceil(4);
            y.par_chunks_mut(rows)
                .zip_eq(data.par_chunks(rows * stride))
                .for_each(|(dst, weights)| {
                    // SAFETY: dispatch checked all three features. project
                    // checks the encoding and exact row extents before loads.
                    unsafe {
                        match packed {
                            Some(blocks) => q8::project(self.encoding, weights, blocks, dst),
                            None => avx2::project(self.encoding, weights, x, dst),
                        }
                    };
                });
        } else {
            let (elements, bytes) = self.encoding.block();
            // Plain numbers are blocks of one value. Decode 32 at a time.
            let blocks = 32usize.div_ceil(elements);
            data.par_chunks_exact(stride)
                .zip_eq(y.par_iter_mut())
                .with_min_len(32)
                .try_for_each(|(r, v)| -> Result<()> {
                    *v = 0.;
                    for (group, values) in r
                        .chunks_exact(blocks * bytes)
                        .zip(x.chunks_exact(blocks * elements))
                    {
                        let mut w = [0.; 256];
                        for (block, w) in
                            group.chunks_exact(bytes).zip(w.chunks_exact_mut(elements))
                        {
                            quant::block(self.encoding, block, w)?;
                        }
                        *v += w.into_iter().zip(values).map(|(a, b)| a * b).sum::<f32>();
                    }
                    Ok(())
                })?;
        }
        Ok(())
    }
}

pub fn simd() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

// Work on independent routed slices. Leave reduction to the device in stable
// router order so the worker count cannot affect rounding.
pub fn run(
    pool: &rayon::ThreadPool,
    matrices: [&Matrix; 3],
    routes: &[u32],
    inputs: &[f32],
    out: &mut [f32],
    quantized: bool,
) -> Result<()> {
    anyhow::ensure!(!quantized || simd(), "Q8_K needs AVX2, FMA and F16C");
    let [gate, up, down] = matrices;
    assert_eq!(routes.len() * 2048, out.len());
    // A decode group shares a single input across every routed gate/up.
    // Keep the block on this stack until install has joined all workers.
    let pack_input = quantized && (uses_q8(gate.encoding) || uses_q8(up.encoding));
    let common = (pack_input && inputs.len() == 2048)
        .then(|| q8::pack::<8>(inputs))
        .transpose()?;
    // Only pack active tokens. All routed experts for a token share this row.
    let mut packed = Vec::new();
    if pack_input && common.is_none() {
        packed.resize_with(inputs.len() / 2048, std::sync::OnceLock::new);
    }
    pool.install(|| {
        routes
            .par_iter()
            .zip(out.par_chunks_exact_mut(2048))
            .try_for_each(|(&pair, dst)| {
                let id = (pair & 255) as usize;
                let token = (pair >> 8) as usize;
                let x = &inputs[token * 2048..(token + 1) * 2048];
                let mut g = [0.; 512];
                let mut u = [0.; 512];
                let blocks = if let Some(one) = &common {
                    Some(one.as_slice())
                } else if pack_input {
                    Some(
                        packed[token]
                            .get_or_init(|| q8::pack::<8>(x))
                            .as_ref()
                            .map_err(|e| anyhow::anyhow!("{e}"))?
                            .as_slice(),
                    )
                } else {
                    None
                };
                let (a, b) = rayon::join(
                    || gate.project(id, x, blocks, &mut g),
                    || up.project(id, x, blocks, &mut u),
                );
                a?;
                b?;
                for (v, t) in g.iter_mut().zip(u) {
                    *v *= t / (1. + (-*v).exp());
                }
                let hidden = (quantized && uses_q8(down.encoding))
                    .then(|| q8::pack::<2>(&g))
                    .transpose()?;
                down.project(id, &g, hidden.as_ref().map(|a| a.as_slice()), dst)
            })
    })
}

#[cfg(test)]
mod tests;
