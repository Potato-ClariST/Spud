//! Plain causal grouped-query attention with RMSNorm and a SwiGLU MLP.
use super::*;
use sha2::{Digest, Sha256};
pub const ID: &str = "dense-gqa-v1";
pub struct DenseGqa;
pub fn signature(spec: &ModelSpec) -> Result<String> {
    Ok(hex::encode(Sha256::digest(serde_json::to_vec(&(
        spec,
        DenseGqa.tensors(spec)?,
    ))?)))
}
impl FamilySchema for DenseGqa {
    fn resolve(&self, m: &Manifest) -> Result<ModelSpec> {
        let s = m.spec.as_ref().context("missing dense specification")?;
        s.validate()?;
        ensure!(
            s.family_id == ID
                && s.dense_rules.is_none()
                && s.ple.is_none()
                && s.vision.is_none()
                && s.mtp.is_none()
                && m.ple.is_none()
                && m.ple_sha256.is_empty()
                && !m.features.vision
                && !m.features.mtp
                && m.required == [ID, "block_le"],
            "inconsistent dense features"
        );
        ensure!(
            !s.attention.gated_query
                && s.layer_kinds.iter().all(|k| matches!(
                    k,
                    LayerKind::GlobalAttention | LayerKind::SlidingWindowAttention { .. }
                )),
            "unsupported dense layer"
        );
        let tok = &m.tokenizer;
        let ids = tok
            .get("tokens")
            .and_then(|v| v.as_array())
            .context("missing dense tokens")?;
        ensure!(
            tok.get("model").is_some_and(|v| v == "gpt2")
                && tok
                    .get("token_type")
                    .and_then(|v| v.as_array())
                    .is_some_and(|t| {
                        t.len() == ids.len()
                            && t.iter().all(|kind| matches!(kind.as_u64(), Some(1..=6)))
                    })
                && ids.len() == s.vocab_size
                && ids.iter().all(|t| t.is_string())
                && tok.get("merges").is_some_and(|m| m.is_array())
                && tok.get("pre").is_some_and(|v| v == "gpt2" || v == "chatml")
                && ids
                    .get(s.special_tokens.start as usize)
                    .is_some_and(|v| v == "<|im_start|>")
                && ids
                    .get(s.special_tokens.end as usize)
                    .is_some_and(|v| v == "<|im_end|>"),
            "invalid ChatML vocabulary"
        );
        ensure!(
            m.graph_sha256 == signature(s)?,
            "dense graph signature mismatch"
        );
        Ok(s.clone())
    }
    fn tensors(&self, s: &ModelSpec) -> Result<BTreeMap<String, Spec>> {
        s.validate()?;
        let FfnSpec::Dense { intermediate } = s.ffn else {
            anyhow::bail!("expected dense FFN")
        };
        let d = s.hidden_size as u64;
        let f = intermediate as u64;
        let a = s.attention;
        let q = (a.query_heads * a.head_dim) as u64;
        let kv = (a.kv_heads * a.head_dim) as u64;
        let mut map = BTreeMap::new();
        let mut add = |name: String, dims: Vec<u64>| {
            map.insert(
                name,
                Spec {
                    role: Role::Decoder,
                    dims,
                },
            );
        };
        add("token_embd.weight".into(), vec![d, s.vocab_size as u64]);
        add("output.weight".into(), vec![d, s.vocab_size as u64]);
        add("output_norm.weight".into(), vec![d]);
        for i in 0..s.num_layers {
            for (name, dims) in [
                ("attn_norm", vec![d]),
                ("attn_q", vec![d, q]),
                ("attn_k", vec![d, kv]),
                ("attn_v", vec![d, kv]),
                ("attn_output", vec![q, d]),
                ("ffn_norm", vec![d]),
                ("ffn_gate", vec![d, f]),
                ("ffn_up", vec![d, f]),
                ("ffn_down", vec![f, d]),
            ] {
                add(format!("blk.{i}.{name}.weight"), dims);
            }
        }
        Ok(map)
    }
}
