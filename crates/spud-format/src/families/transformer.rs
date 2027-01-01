//! Metadata shared by direct, pre/post-normalized dense GGUF families.
use super::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
pub struct Metadata<'a>(pub &'a BTreeMap<String, Value>, pub &'static str);
impl Metadata<'_> {
    pub fn get(&self, key: &str) -> Result<&Value> {
        self.0
            .get(&format!("{}.{key}", self.1))
            .with_context(|| format!("missing {key}"))
    }
    pub fn size(&self, key: &str) -> Result<usize> {
        let n = self.get(key)?.as_u64().context("unsigned dimension")?;
        ensure!((1..=1 << 24).contains(&n), "invalid {key}");
        Ok(n as usize)
    }
    pub fn float(&self, key: &str) -> Result<f32> {
        Ok(self.get(key)?.as_f64().context("expected number")? as f32)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn spec(
        &self,
        id: &str,
        tokens: SpecialTokens,
        graph: TransformerGraph,
        positions: Vec<PositionEncoding>,
        post: f32,
        scale: f32,
        gated: bool,
    ) -> Result<ModelSpec> {
        let layers = self.size("block_count")?;
        let window = self.size("attention.sliding_window")?;
        let pattern = self
            .get("attention.sliding_window_pattern")?
            .as_array()
            .context("missing schedule")?;
        ensure!(pattern.len() == layers && layers <= 4096 && graph.layers.len() == layers);
        let layer_kinds = pattern
            .iter()
            .map(|v| {
                Ok(if v.as_bool().context("invalid schedule")? {
                    LayerKind::SlidingWindowAttention { window }
                } else {
                    LayerKind::GlobalAttention
                })
            })
            .collect::<Result<_>>()?;
        let a = graph.layers[0];
        let spec = ModelSpec {
            family_id: id.into(),
            num_layers: layers,
            layer_kinds,
            hidden_size: self.size("embedding_length")?,
            vocab_size: self
                .0
                .get("tokenizer.ggml.tokens")
                .and_then(Value::as_array)
                .context("vocabulary")?
                .len(),
            attention: AttentionSpec {
                query_heads: a.heads,
                kv_heads: a.kv,
                head_dim: a.dim,
                gated_query: gated,
                rope_spec: RopeSpec {
                    dimensions: a.rotary,
                    base: a.base as u64,
                },
            },
            ffn: FfnSpec::Dense {
                intermediate: self.size("feed_forward_length")?,
            },
            ple: None,
            mtp: None,
            vision: None,
            special_tokens: tokens,
            dense_rules: Some(DenseRules {
                graph,
                positions,
                context: self.size("context_length")?,
                rms_norm_eps: self.float("attention.layer_norm_rms_epsilon")?,
                post_norm_eps: post,
                norm_offset: 0.,
                normalize_embedding: gated,
                qk_norm: true,
                gate: if gated {
                    AttentionGate::SeparateSigmoid
                } else {
                    AttentionGate::None
                },
                logit_scale: scale,
                logit_softcap: self.float("final_logit_softcapping")?,
            }),
            nemochonk_rules: None,
        };
        spec.validate()?;
        Ok(spec)
    }
    pub fn tokens(&self, start: &str, end: &str) -> Result<SpecialTokens> {
        let id = |name: &str| -> Result<u32> {
            Ok(self
                .0
                .get(name)
                .and_then(Value::as_u64)
                .context("missing token ID")?
                .try_into()?)
        };
        let find = |s: &str| -> Result<u32> {
            Ok(self
                .0
                .get("tokenizer.ggml.tokens")
                .and_then(Value::as_array)
                .context("missing vocabulary")?
                .iter()
                .position(|t| t == s)
                .context("missing delimiter")?
                .try_into()?)
        };
        Ok(SpecialTokens {
            bos: Some(id("tokenizer.ggml.bos_token_id")?),
            eos: id("tokenizer.ggml.eos_token_id")?,
            start: find(start)?,
            end: find(end)?,
            think: None,
            tool: None,
        })
    }
}
pub fn signature(s: &ModelSpec) -> Result<String> {
    Ok(hex::encode(Sha256::digest(serde_json::to_vec(&(
        s,
        Transformer.tensors(s)?,
    ))?)))
}
pub struct Transformer;
impl FamilySchema for Transformer {
    fn resolve(&self, _: &Manifest) -> Result<ModelSpec> {
        anyhow::bail!("direct GGUF only")
    }
    fn tensors(&self, s: &ModelSpec) -> Result<BTreeMap<String, Spec>> {
        s.validate()?;
        let r = s
            .dense_rules
            .as_ref()
            .context("missing transformer graph")?;
        let mut map = dense::DenseGqa.tensors(s)?;
        if r.graph.tied {
            map.remove("output.weight");
        }
        let h = s.hidden_size as u64;
        for (i, l) in r.graph.layers.iter().enumerate() {
            let d = l.dim as u64;
            let q = d * l.heads as u64;
            let kv = d * l.kv as u64;
            let mut add = |name: &str, dims: Vec<u64>| {
                map.insert(
                    format!("blk.{i}.{name}.weight"),
                    Spec {
                        role: Role::Decoder,
                        dims,
                    },
                );
            };
            add("attn_q", vec![h, q]);
            add("attn_k", vec![h, kv]);
            add("attn_v", vec![h, kv]);
            add("attn_output", vec![q, h]);
            if s.attention.gated_query {
                add("attn_gate", vec![h, q]);
            }
            if r.qk_norm {
                add("attn_q_norm", vec![d]);
                add("attn_k_norm", vec![d]);
            }
            add("post_attention_norm", vec![h]);
            add("post_ffw_norm", vec![h]);
            if r.graph.layer_scale {
                add("layer_output_scale", vec![1]);
            }
            if l.tied_kv {
                map.remove(&format!("blk.{i}.attn_v.weight"));
            }
            if l.frequencies {
                map.insert(
                    "rope_freqs.weight".into(),
                    Spec {
                        role: Role::Decoder,
                        dims: vec![d / 2],
                    },
                );
            }
        }
        Ok(map)
    }
}
