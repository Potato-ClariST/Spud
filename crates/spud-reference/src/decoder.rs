use crate::{
    Backing, Gemv, Layer, Observer, Weights,
    attention::{Conv, Delta, Sparse, softmax},
    dot, rms, sigmoid,
};
use anyhow::{Result, ensure};
use spud_format::graph::{PleHash, TABLE, VOCAB};

const H: usize = 2048;
const EOT: u32 = 248044;

#[derive(Clone)]
enum Mixer {
    Delta(Delta),
    Sparse(Sparse),
}

/// The complete causal state belongs to one sequence. Cloning also snapshots
/// PLE and unfinished index blocks. Never reuse a failed step.
#[derive(Clone)]
pub struct State {
    mixers: Vec<Mixer>,
    ple: Conv,
    history: [u32; 2],
    position: usize,
}
impl Default for State {
    fn default() -> Self {
        Self {
            mixers: (0..40)
                .map(|i| {
                    if i % 4 == 3 {
                        Mixer::Sparse(Sparse::default())
                    } else {
                        Mixer::Delta(Delta::default())
                    }
                })
                .collect(),
            ple: Conv::default(),
            history: [EOT; 2],
            position: 0,
        }
    }
}

pub fn addresses(hash: &PleHash, ids: [u32; 3]) -> [u64; 16] {
    let products: [_; 3] =
        std::array::from_fn(|i| u64::from(ids[i]).wrapping_mul(hash.multipliers[i]));
    std::array::from_fn(|i| {
        let key = products[0] ^ products[1] ^ if i >= 8 { products[2] } else { 0 };
        hash.offsets[i] + key % hash.sizes[i]
    })
}

fn route(logits: &[f32]) -> Vec<(usize, f32)> {
    let mut ids: Vec<_> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    ids.truncate(8);
    let mut weights: Vec<_> = ids.iter().map(|&i| logits[i]).collect();
    softmax(&mut weights);
    ids.into_iter().zip(weights).collect()
}

fn ple_weight(score: f32) -> f32 {
    if score == 0. {
        return 0.5;
    }
    sigmoid(score.signum() * score.abs().max(1e-6).sqrt())
}

impl<S: Backing> Layer<'_, S> {
    fn read(&mut self, sub: &str, streams: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut normalized = streams.to_vec();
        let gains = self.get(&format!("{sub}_norm.weight"))?;
        for (v, g) in normalized
            .as_chunks_mut::<H>()
            .0
            .iter_mut()
            .zip(gains.as_chunks::<H>().0)
        {
            rms(v, g);
        }
        let down = if matches!(sub, "output_hc" | "nextn.hc_head") {
            "down"
        } else {
            "down_inject"
        };
        let mut code = self.mv(&format!("{sub}_{down}"), &normalized)?;
        let mut inject = code.split_off(256);
        for a in &mut inject {
            *a *= 0.25;
        }
        self.trace("hc_inject", &inject)?;
        for c in &mut code {
            *c *= 0.25;
            *c *= sigmoid(*c);
        }
        for a in &mut inject {
            *a = 2. * sigmoid(*a);
        }
        let gates = self.mv(&format!("{sub}_up"), &code)?;
        self.trace("hc_gate", &gates)?;
        let mut input = vec![0.; H];
        for (i, (v, g)) in normalized.into_iter().zip(gates).enumerate() {
            input[i % H] += 0.25 * v * sigmoid(g);
        }
        self.trace("hc_mixed", &input)?;
        Ok((input, inject))
    }

    fn expert(&mut self, id: Option<usize>, x: &[f32]) -> Result<Vec<f32>> {
        let group = if id.is_some() { "exps" } else { "shexp" };
        let mut project = |op: &str, input: &[f32]| {
            self.pack.project(
                self.backend,
                &format!("{}ffn_{op}_{group}.weight", self.prefix),
                id,
                input,
            )
        };
        let mut v = project("gate", x)?;
        for (g, u) in v.iter_mut().zip(project("up", x)?) {
            *g *= sigmoid(*g) * u;
        }
        project("down", &v)
    }

    fn moe(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let scores = self.mv("ffn_gate_inp", x)?;
        self.trace("ffn_moe_logits", &scores)?;
        let routes = route(&scores);
        if let Some(obs) = &mut self.observer {
            let (ids, weights): (Vec<_>, Vec<_>) =
                routes.iter().map(|&(i, w)| (i as u32, w)).unzip();
            obs.indices(self.index, "ffn_moe_topk", &ids)?;
            obs.values(self.index, "ffn_moe_weights_norm", &weights)?;
        }
        let mut y = self.expert(None, x)?;
        let gate = sigmoid(dot(&self.get("ffn_gate_inp_shexp.weight")?, x));
        self.trace("shared_expert_gate_sigmoid", &[gate])?;
        for value in &mut y {
            *value *= gate;
        }
        for (id, w) in routes {
            for (value, term) in y.iter_mut().zip(self.expert(Some(id), x)?) {
                *value += w * term;
            }
        }
        self.trace("ffn_out", &y)?;
        Ok(y)
    }

    fn ple(&mut self, ids: [u32; 3], conv: &mut Conv, streams: &mut [f32]) -> Result<()> {
        let mut embedding = Vec::with_capacity(H);
        let rows = addresses(self.pack.ple_hash()?, ids);
        if let Some(obs) = &mut self.observer {
            obs.indices(self.index, "ple_rows", &rows.map(|r| r as u32))?;
        }
        for row in rows {
            embedding.extend(self.pack.row(TABLE, row)?);
        }
        self.trace("ple_embd", &embedding)?;
        let mut keys = self.mv("ple_key", &embedding)?;
        let values = self.mv("ple_value", &embedding)?;
        let qn = self.get("ple_norm_query.weight")?;
        let kn = self.get("ple_norm_key.weight")?;
        let cn = self.get("ple_norm_conv.weight")?;
        let mut gated = vec![0.; 4 * H];
        let mut gates = [0.; 4];
        for (i, gate) in gates.iter_mut().enumerate() {
            let range = i * H..(i + 1) * H;
            let mut query = streams[range.clone()].to_vec();
            rms(&mut query, &qn[range.clone()]);
            let key = &mut keys[range.clone()];
            rms(key, &kn[range.clone()]);
            let score = dot(&query, key) / (H as f32).sqrt();
            let weight = ple_weight(score);
            *gate = weight;
            for ((v, x), &value) in gated[range.clone()]
                .iter_mut()
                .zip(&mut streams[range.clone()])
                .zip(&values)
            {
                *v = weight * value;
                *x += *v;
            }
            rms(&mut gated[range.clone()], &cn[range]);
        }
        self.trace("ple_gate", &gates)?;
        let convolved = conv.step(gated, &self.get("ple_conv1d.weight")?, 3);
        self.trace("ple_conv_out", &convolved)?;
        for (x, v) in streams.iter_mut().zip(convolved) {
            *x += v;
        }
        Ok(())
    }
}

fn inject(streams: &mut [f32], weights: &[f32], y: &[f32]) {
    for (stream, w) in streams.as_chunks_mut::<H>().0.iter_mut().zip(weights) {
        for (x, v) in stream.iter_mut().zip(y) {
            *x += w * v;
        }
    }
}

/// Qwen4 block 40, adapted from llama.cpp 65c9b158 graph_mtp (MIT).
/// Each input pairs the current token with the *preceding* trunk residual.
/// For a second proposal, feed back the first draft residual instead.
#[derive(Clone)]
pub struct Mtp(Sparse);

impl Mtp {
    pub fn q8() -> Self {
        let mut cache = Sparse::default();
        cache.q8 = true;
        Self(cache)
    }

    pub fn step(
        &mut self,
        pack: &mut Weights<impl Backing>,
        backend: &mut dyn Gemv,
        token: u32,
        previous: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(pack.inventory.features.mtp && previous.len() == 4 * H);
        let mut embedding = pack.row("token_embd.weight", u64::from(token))?;
        let mut hidden = previous.to_vec();
        let mut l = Layer {
            pack,
            backend,
            prefix: "blk.40.".into(),
            index: 40,
            observer: None,
        };
        rms(&mut embedding, &l.get("nextn.enorm.weight")?);
        // A single normalization across all four streams, unlike HC reads.
        rms(&mut hidden, &l.get("nextn.hnorm.weight")?);
        let mut streams = Vec::with_capacity(4 * H);
        for h in hidden.as_chunks::<H>().0 {
            streams.extend(l.mv("nextn.eh_proj", &[&embedding[..], h].concat())?);
        }
        let (input, gate) = l.read("hc_attn", &streams)?;
        inject(&mut streams, &gate, &self.0.step(&mut l, &input)?);
        let (input, gate) = l.read("hc_ffn", &streams)?;
        inject(&mut streams, &gate, &l.moe(&input)?);
        let (input, _) = l.read("nextn.hc_head", &streams)?;
        l.prefix.clear();
        Ok((streams, l.mv("output", &input)?))
    }
}

impl State {
    /// Simulate the resident cache's storage precision for independent comparisons.
    pub fn q8() -> Self {
        let mut state = Self::default();
        for mixer in &mut state.mixers {
            if let Mixer::Sparse(s) = mixer {
                s.q8 = true;
            }
        }
        state
    }

    /// Advance once. The callback sees all four streams after each layer.
    /// Skip the output projection on prompt tokens whose logits are unused.
    pub fn step(
        &mut self,
        pack: &mut Weights<impl Backing>,
        backend: &mut dyn Gemv,
        token: u32,
        logits: bool,
        mut tap: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<Vec<f32>> {
        self.advance(pack, backend, token, logits, &mut tap, None)
    }

    /// Collect intermediate values from the same scalar graph, including layer outputs.
    pub fn observe(
        &mut self,
        pack: &mut Weights<impl Backing>,
        backend: &mut dyn Gemv,
        token: u32,
        observer: &mut dyn Observer,
    ) -> Result<Vec<f32>> {
        self.advance(
            pack,
            backend,
            token,
            true,
            &mut |_, _| Ok(()),
            Some(observer),
        )
    }

    fn advance(
        &mut self,
        pack: &mut Weights<impl Backing>,
        backend: &mut dyn Gemv,
        token: u32,
        logits: bool,
        tap: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
        mut observer: Option<&mut dyn Observer>,
    ) -> Result<Vec<f32>> {
        ensure!(
            pack.spec.is_qwen4() && u64::from(token) < VOCAB && self.position < 1048576,
            "invalid token or context length"
        );
        let mut streams = pack.row("token_embd.weight", u64::from(token))?.repeat(4);
        for (i, mixer) in self.mixers.iter_mut().enumerate() {
            let mut l = Layer {
                pack,
                backend,
                prefix: format!("blk.{i}."),
                index: i,
                observer: observer.as_mut().map(|obs| &mut **obs as &mut dyn Observer),
            };
            if i == 1 {
                l.ple(
                    [token, self.history[0], self.history[1]],
                    &mut self.ple,
                    &mut streams,
                )?;
            }
            let (input, weights) = l.read("hc_attn", &streams)?;
            let attention = match mixer {
                Mixer::Delta(s) => s.step(&mut l, &input)?,
                Mixer::Sparse(s) => s.step(&mut l, &input)?,
            };
            inject(&mut streams, &weights, &attention);
            l.trace("hc_combine", &streams)?;
            let (input, weights) = l.read("hc_ffn", &streams)?;
            inject(&mut streams, &weights, &l.moe(&input)?);
            ensure!(streams.iter().all(|v| v.is_finite()), "nonfinite layer {i}");
            l.trace("l_last", &streams)?;
            tap(i, &streams)?;
        }
        self.position += 1;
        self.history = if token == EOT {
            [EOT; 2]
        } else {
            [token, self.history[0]]
        };
        if !logits {
            return Ok(Vec::new());
        }
        let mut output = Layer {
            pack,
            backend,
            prefix: String::new(),
            index: 40,
            observer: None,
        };
        let (input, _) = output.read("output_hc", &streams)?;
        output.mv("output", &input)
    }
}

#[cfg(test)]
mod tests;
