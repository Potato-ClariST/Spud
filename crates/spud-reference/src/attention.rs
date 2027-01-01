//! Token-at-a-time Gated DeltaNet and Qwen Sparse Attention.
//! Equations 1–16 in https://arxiv.org/abs/2608.30320
use crate::{Layer, dot, rms, sigmoid};
use anyhow::{Result, ensure};
use std::collections::VecDeque;

#[derive(Clone, Default)]
pub(crate) struct Conv(VecDeque<Vec<f32>>);
impl Conv {
    pub fn step(&mut self, x: Vec<f32>, w: &[f32], dilation: usize) -> Vec<f32> {
        assert_eq!(x.len() * 4, w.len());
        self.0.push_front(x);
        let mut out = vec![0.; w.len() / 4];
        for (i, history) in self.0.iter().step_by(dilation).take(4).enumerate() {
            for (j, (v, h)) in out.iter_mut().zip(history).enumerate() {
                *v += w[j * 4 + 3 - i] * h;
            }
        }
        self.0.truncate(3 * dilation);
        for y in &mut out {
            *y *= sigmoid(*y);
        }
        out
    }
}

#[derive(Clone, Default)]
pub(crate) struct Delta {
    conv: Conv,
    memory: Vec<f32>,
}

fn unit(x: &mut [f32]) {
    let inv = (dot(x, x) + 1e-6).sqrt().recip();
    for y in x {
        *y *= inv;
    }
}

// State is stored transposed, one contiguous row per value component.
fn update(
    memory: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    out: &mut [f32],
) {
    let scale = (q.len() as f32).sqrt().recip();
    for ((row, &value), y) in memory.chunks_exact_mut(k.len()).zip(v).zip(out) {
        for w in &mut *row {
            *w *= decay;
        }
        let correction = beta * (value - dot(row, k));
        for (w, key) in row.iter_mut().zip(k) {
            *w += correction * key;
        }
        *y = scale * dot(row, q);
    }
}

impl Delta {
    pub fn step(&mut self, l: &mut Layer<'_, impl crate::Backing>, x: &[f32]) -> Result<Vec<f32>> {
        let mut fused = l.mv("attn_qkv_gate", x)?;
        let z = fused.split_off(8192);
        let mut qkv = self.conv.step(fused, &l.get("ssm_conv1d.weight")?, 1);
        let ba = l.mv("ssm_beta_alpha", x)?;
        l.trace("beta_alpha", &ba)?;
        let bias = l.get("ssm_dt.bias")?;
        let a = l.get("ssm_a")?;
        let norm = l.get("ssm_norm.weight")?;
        for head in qkv[..4096].as_chunks_mut::<128>().0 {
            unit(head);
        }
        l.trace("q_conv_predelta", &qkv[..2048])?;
        l.trace("k_conv_predelta", &qkv[2048..4096])?;
        let mut y = vec![0.; 4096];
        self.memory.resize(32 * 128 * 128, 0.);
        for (h, mem) in self
            .memory
            .as_chunks_mut::<{ 128 * 128 }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let start = h % 16 * 128;
            let q = &qkv[start..start + 128];
            let k = &qkv[2048 + start..2048 + start + 128];
            let v = &qkv[4096 + h * 128..4096 + (h + 1) * 128];
            let dt = ba[32 + h] + bias[h];
            let softplus = dt.max(0.) + (-dt.abs()).exp().ln_1p();
            // The pack stores the negative exponential of A directly.
            let decay = (a[h] * softplus).exp();
            let head = &mut y[h * 128..(h + 1) * 128];
            update(mem, q, k, v, decay, sigmoid(ba[h]), head);
            rms(head, &norm);
            for (val, gate) in head.iter_mut().zip(&z[h * 128..]) {
                *val *= sigmoid(*gate);
            }
        }
        l.trace("final_output", &y)?;
        l.mv("ssm_out", &y)
    }
}

#[derive(Clone, Default)]
pub(crate) struct Sparse {
    pub q8: bool,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    blocks: Vec<Vec<f32>>,
    pending: Vec<f32>,
}

/// Scalar Q8 storage oracle. Round the scale to binary16 before coding.
/// The reference retains expanded samples for its ordinary dot products.
pub fn roundtrip_q8(x: &mut [f32]) -> Result<()> {
    ensure!(x.len().is_multiple_of(32), "incomplete Q8 group");
    for group in x.as_chunks_mut::<32>().0 {
        let max = group.iter().map(|x| x.abs()).fold(0., f32::max);
        let scale = half::f16::from_f32(max / 127.).to_f32();
        ensure!(
            scale.is_finite() && group.iter().all(|v| v.is_finite()),
            "invalid Q8 input"
        );
        for v in group {
            *v = if scale == 0. {
                0.
            } else {
                (*v / scale).round_ties_even().clamp(-127., 127.) * scale
            };
        }
    }
    Ok(())
}

fn rotary(x: &mut [f32], pos: usize) {
    for i in 0..32 {
        let theta = pos as f64 * 1e7f64.powf(-(i as f64) / 32.);
        let (sin, cos) = theta.sin_cos();
        let (a, b) = (x[i], x[i + 32]);
        x[i] = a * cos as f32 - b * sin as f32;
        x[i + 32] = a * sin as f32 + b * cos as f32;
    }
}

pub(crate) fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in &mut *values {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in values {
        *v /= sum;
    }
}

fn attention_softmax(scores: &mut [f32]) -> Result<()> {
    ensure!(
        !scores.is_empty() && scores.iter().all(|x| x.is_finite()),
        "invalid attention scores"
    );
    softmax(scores);
    Ok(())
}

fn select(blocks: &[Vec<f32>], query: &[f32], tokens: usize) -> Vec<usize> {
    if blocks.len() <= 512 {
        return (0..tokens).collect();
    }
    let scores: Vec<f32> = blocks
        .iter()
        .map(|key| {
            query
                .as_chunks::<128>()
                .0
                .iter()
                .map(|q| dot(q, key).max(0.))
                .sum()
        })
        .collect();
    let mut order: Vec<_> = (0..blocks.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate(512);
    order.sort_unstable();
    order
        .into_iter()
        .flat_map(|i| 4 * i..4 * i + 4)
        .chain(blocks.len() * 4..tokens)
        .collect()
}

impl Sparse {
    fn positions(
        &mut self,
        l: &mut Layer<'_, impl crate::Backing>,
        x: &[f32],
        pos: usize,
    ) -> Result<Vec<usize>> {
        self.pending.resize(128, 0.);
        let raw = l.mv("indexer.k_proj", x)?;
        l.trace("indexer_k_raw", &raw)?;
        for (s, v) in self.pending.iter_mut().zip(raw) {
            *s += v * 0.25;
        }
        if pos % 4 == 3 {
            let mut k = std::mem::take(&mut self.pending);
            rms(&mut k, &l.get("indexer.k_norm.weight")?);
            rotary(&mut k, pos - 3);
            l.trace("indexer_pool_k_new", &k)?;
            self.blocks.push(k);
        }
        if self.blocks.len() <= 512 {
            return Ok((0..=pos).collect());
        }
        let mut q = l.mv("indexer.q_proj", x)?;
        let norm = l.get("indexer.q_norm.weight")?;
        for h in q.as_chunks_mut::<128>().0 {
            rms(h, &norm);
            rotary(h, pos);
        }
        Ok(select(&self.blocks, &q, pos + 1))
    }

    pub fn step(&mut self, l: &mut Layer<'_, impl crate::Backing>, x: &[f32]) -> Result<Vec<f32>> {
        let pos = self.keys.len();
        let positions = self.positions(l, x, pos)?;
        if let Some(obs) = &mut l.observer {
            let ids = positions.iter().map(|&p| p as u32).collect::<Vec<_>>();
            obs.indices(l.index, "selected", &ids)?;
        }
        let mut k = l.mv("attn_k", x)?;
        let kn = l.get("attn_k_norm.weight")?;
        for h in k.as_chunks_mut::<256>().0 {
            rms(h, &kn);
            rotary(h, pos);
        }
        let mut v = l.mv("attn_v", x)?;
        if self.q8 {
            l.trace("key_input", &k)?;
            l.trace("value_input", &v)?;
            roundtrip_q8(&mut k)?;
            roundtrip_q8(&mut v)?;
            l.trace("key_q8", &k)?;
            l.trace("value_q8", &v)?;
        }
        self.keys.push(k);
        self.values.push(v);
        let mut q = l.mv("attn_q", x)?;
        if l.observer.is_some() {
            for (offset, name) in [(0, "Qcur_reshaped"), (256, "gate_reshaped")] {
                let values = q
                    .as_chunks::<512>()
                    .0
                    .iter()
                    .flat_map(|pair| pair[offset..offset + 256].iter().copied())
                    .collect::<Vec<_>>();
                l.trace(name, &values)?;
            }
        }
        let qn = l.get("attn_q_norm.weight")?;
        let mut out = vec![0.; 4096];
        for (h, pair) in q.as_chunks_mut::<512>().0.iter_mut().enumerate() {
            let (query, gate) = pair.split_at_mut(256);
            rms(query, &qn);
            rotary(query, pos);
            let start = h / 8 * 256;
            let mut scores: Vec<_> = positions
                .iter()
                .map(|&i| dot(query, &self.keys[i][start..start + 256]) / 16.)
                .collect();
            attention_softmax(&mut scores)?;
            let head = &mut out[256 * h..256 * h + 256];
            for (&i, w) in positions.iter().zip(scores) {
                for (y, v) in head.iter_mut().zip(&self.values[i][start..]) {
                    *y += w * v;
                }
            }
            for (y, g) in head.iter_mut().zip(gate) {
                *y *= sigmoid(*g);
            }
        }
        l.trace("attn_gated", &out)?;
        l.mv("attn_output", &out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_requires_finite_nonempty_scores() {
        assert!(attention_softmax(&mut []).is_err());
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(attention_softmax(&mut [1., x, 3.]).is_err());
        }
    }
    #[test]
    fn q8_group_rounding_and_zero() -> Result<()> {
        let mut x = [0.; 96];
        x[..5].copy_from_slice(&[-127., -1.5, 0.5, 2.5, 3.5]);
        x[64] = 63.5;
        x[65] = 0.76;
        roundtrip_q8(&mut x)?;
        assert_eq!(&x[..5], &[-127., -2., 0., 2., 4.]);
        assert_eq!(&x[32..64], &[0.; 32]);
        assert_eq!(&x[64..66], &[63.5, 1.]);
        x[1] = f32::NAN;
        assert!(roundtrip_q8(&mut x).is_err());
        Ok(())
    }
    #[test]
    fn decay_precedes_prediction() {
        let mut mem = [2., 4., 0., 2.];
        let mut y = [0.; 2];
        update(&mut mem, &[1., 1.], &[1., 0.], &[3., 2.], 0.5, 0.5, &mut y);
        assert_eq!(mem, [2., 2., 1., 1.]);
        assert!((y[0] - 4. / 2f32.sqrt()).abs() < 1e-6);
        assert_eq!(y[1], y[0] / 2.);
    }
    #[test]
    fn dilation_and_causality() {
        let mut c = Conv::default();
        for i in 1..=11 {
            let y = c.step(vec![i as f32], &[1., 0., 0., 0.], 3);
            let v = (i as f32 - 9.).max(0.);
            assert_eq!(y[0], v * sigmoid(v));
        }
        assert_eq!(c.0.len(), 9);
    }
    #[test]
    fn completed_blocks_then_tail() {
        let mut blocks = vec![vec![0.; 128]; 513];
        blocks[512][0] = 1.;
        let chosen = select(&blocks, &[1.; 512], 2055);
        assert_eq!(chosen.len(), 2051);
        assert_eq!(
            &chosen[2040..],
            &[
                2040, 2041, 2042, 2043, 2048, 2049, 2050, 2051, 2052, 2053, 2054
            ]
        );
    }
}
