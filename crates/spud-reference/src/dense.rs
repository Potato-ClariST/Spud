//! Small dense reference adapter. The GPU decoder never receives this graph.
use crate::{WeightSource, dot, rms, sigmoid};
use anyhow::{Context, Result, ensure};
use spud_format::{AttentionSpec, LayerKind, ModelSpec, layout::Encoding};
use std::{collections::HashMap, io::SeekFrom};
pub struct DenseModel {
    spec: ModelSpec,
    weights: HashMap<String, Vec<f32>>,
}
#[derive(Default)]
pub(crate) struct History {
    pub(crate) keys: Vec<f32>,
    pub(crate) values: Vec<f32>,
}
pub struct DenseState<'a> {
    model: &'a DenseModel,
    layers: Vec<History>,
    position: usize,
    context: usize,
}

impl DenseModel {
    /// The initial scalar executor accepts FP32 only. Planning remains
    /// available for larger and quantized future backends.
    pub fn load(source: &dyn WeightSource) -> Result<Self> {
        let spec = source.spec();
        spec.validate()?;
        ensure!(
            spec.family_id == spud_format::families::dense::ID,
            "not a dense GQA pack"
        );
        let mut reader = source.reader()?;
        let mut weights = HashMap::new();
        let mut total = 0u64;
        for t in &source.inventory().tensors {
            total = total
                .checked_add(t.stored_bytes)
                .context("weight size overflow")?;
            ensure!(
                total <= 128 << 20 && t.encoding == Encoding::F32,
                "dense scalar backend requires <=128 MiB of FP32 weights"
            );
            reader.seek(SeekFrom::Start(t.offset))?;
            let mut values = vec![0f32; t.stored_bytes as usize / 4];
            let mut buf = [0u8; 16384];
            for part in values.chunks_mut(4096) {
                let raw = &mut buf[..part.len() * 4];
                reader.read_exact(raw)?;
                for (dst, b) in part.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(*b);
                }
            }
            ensure!(
                values.iter().all(|x| x.is_finite()),
                "nonfinite tensor {}",
                t.name
            );
            weights.insert(t.name.clone(), values);
        }
        Ok(Self {
            spec: spec.clone(),
            weights,
        })
    }
    pub fn state(&self, context: usize) -> Result<DenseState<'_>> {
        ensure!((1..=1048576).contains(&context), "invalid dense context");
        Ok(DenseState {
            model: self,
            layers: (0..self.spec.num_layers)
                .map(|_| History::default())
                .collect(),
            position: 0,
            context,
        })
    }
    fn mv(&self, key: &str, x: &[f32]) -> Vec<f32> {
        self.weights[key]
            .chunks_exact(x.len())
            .map(|w| dot(x, w))
            .collect()
    }
}
fn rotate(x: &mut [f32], a: AttentionSpec, pos: usize) {
    let dim = a.rope_spec.dimensions;
    for head in x.chunks_exact_mut(a.head_dim) {
        for i in 0..dim / 2 {
            let theta = pos as f64 * (a.rope_spec.base as f64).powf(-2. * i as f64 / dim as f64);
            let (sin, cos) = theta.sin_cos();
            let (lo, hi) = (head[i], head[i + dim / 2]);
            head[i] = lo * cos as f32 - hi * sin as f32;
            head[i + dim / 2] = lo * sin as f32 + hi * cos as f32;
        }
    }
}
impl History {
    pub(crate) fn attend(
        &mut self,
        a: AttentionSpec,
        kind: LayerKind,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        pos: usize,
    ) -> Vec<f32> {
        let stride = a.kv_heads * a.head_dim;
        let (row, n) = match kind {
            LayerKind::SlidingWindowAttention { window } => (pos % window, window.min(pos + 1)),
            _ => (pos, pos + 1),
        };
        if row == self.keys.len() / stride {
            self.keys.extend_from_slice(k);
            self.values.extend_from_slice(v);
        } else {
            self.keys[row * stride..(row + 1) * stride].copy_from_slice(k);
            self.values[row * stride..(row + 1) * stride].copy_from_slice(v);
        }
        let mut out = vec![0.; q.len()];
        let mut scores = vec![0f32; n];
        for (head, query) in q.chunks_exact(a.head_dim).enumerate() {
            let first = (head / (a.query_heads / a.kv_heads)) * a.head_dim;
            let base = |i: usize| ((pos + 1 - n + i) % n) * stride + first;
            for (i, score) in scores.iter_mut().enumerate() {
                *score = dot(query, &self.keys[base(i)..base(i) + a.head_dim])
                    / (a.head_dim as f32).sqrt();
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for p in &mut scores {
                *p = if a.gated_query {
                    f64::from(*p - max).exp() as f32
                } else {
                    (*p - max).exp()
                };
                sum += *p;
            }
            let dst = &mut out[head * a.head_dim..(head + 1) * a.head_dim];
            for (i, &score) in scores.iter().enumerate() {
                for (x, y) in dst.iter_mut().zip(&self.values[base(i)..]) {
                    *x += (score / sum) * y;
                }
            }
        }
        out
    }
}
impl DenseState<'_> {
    pub fn step(&mut self, token: u32, logits: bool) -> Result<Vec<f32>> {
        let m = self.model;
        let spec = &m.spec;
        ensure!(
            (token as usize) < spec.vocab_size && self.position < self.context,
            "invalid token or context"
        );
        let h = spec.hidden_size;
        let start = token as usize * h;
        let mut x = m.weights["token_embd.weight"][start..start + h].to_vec();
        for (i, cache) in self.layers.iter_mut().enumerate() {
            let key = |name: &str| format!("blk.{i}.{name}.weight");
            let mv = |name: &str, x: &[f32]| m.mv(&key(name), x);
            let mut norm = x.clone();
            rms(&mut norm, &m.weights[&key("attn_norm")]);
            let mut q = mv("attn_q", &norm);
            let mut k = mv("attn_k", &norm);
            let v = mv("attn_v", &norm);
            rotate(&mut q, spec.attention, self.position);
            rotate(&mut k, spec.attention, self.position);
            let mix = cache.attend(
                spec.attention,
                spec.layer_kinds[i],
                &q,
                &k,
                &v,
                self.position,
            );
            for (x, y) in x.iter_mut().zip(mv("attn_output", &mix)) {
                *x += y;
            }
            norm.copy_from_slice(&x);
            rms(&mut norm, &m.weights[&key("ffn_norm")]);
            let mut gate = mv("ffn_gate", &norm);
            for (g, u) in gate.iter_mut().zip(mv("ffn_up", &norm)) {
                *g *= sigmoid(*g) * u;
            }
            for (x, y) in x.iter_mut().zip(mv("ffn_down", &gate)) {
                *x += y;
            }
            ensure!(x.iter().all(|x| x.is_finite()), "nonfinite dense state");
        }
        self.position += 1;
        if !logits {
            return Ok(Vec::new());
        }
        rms(&mut x, &m.weights["output_norm.weight"]);
        let y = m.mv("output.weight", &x);
        ensure!(y.iter().all(|x| x.is_finite()), "nonfinite dense logits");
        Ok(y)
    }
}
