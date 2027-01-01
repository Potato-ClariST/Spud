//! Mistral 5 NemoChonk hybrid GDP + DSA Sparse Attention + Latent MoE family.
use super::transformer::Metadata;
use super::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const ARCH: &str = "nemochonk";
pub const ID: &str = "nemochonk";
pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
pub const INST_START: u32 = 3;
pub const INST_END: u32 = 4;
pub const THINK_START: u32 = 34;
pub const THINK_END: u32 = 35;
pub const TOOL_CALLS: u32 = 9;
pub const TOOL_ARGS: u32 = 32;
pub const SPECIAL_TOKEN_PIECES: [(u32, &str); 8] = [
    (BOS, "<s>"),
    (EOS, "</s>"),
    (INST_START, "[INST]"),
    (INST_END, "[/INST]"),
    (TOOL_CALLS, "[TOOL_CALLS]"),
    (TOOL_ARGS, "[ARGS]"),
    (THINK_START, "[THINK]"),
    (THINK_END, "[/THINK]"),
];

pub fn validate_special_tokens(vocab: &[Value], tokens: &SpecialTokens) -> Result<()> {
    ensure!(
        tokens.bos == Some(BOS)
            && tokens.eos == EOS
            && tokens.start == INST_START
            && tokens.end == INST_END,
        "nemochonk special token IDs mismatch expected constants (bos={:?}, eos={}, start={}, end={})",
        tokens.bos,
        tokens.eos,
        tokens.start,
        tokens.end
    );
    for (id, expected) in SPECIAL_TOKEN_PIECES {
        let actual = vocab
            .get(id as usize)
            .and_then(Value::as_str)
            .with_context(|| format!("missing special token id {id} ({expected}) in vocabulary"))?;
        ensure!(
            actual == expected,
            "nemochonk special token id {id} mismatch: expected {expected:?}, got {actual:?}"
        );
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum NemoChonkFfn {
    None,
    Dense { intermediate: usize },
    MoE { intermediate: usize },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct NemoChonkLayer {
    pub is_gdp: bool,
    pub ffn: NemoChonkFfn,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NemoChonkRules {
    pub context: usize,
    pub rms_norm_eps: f32,
    pub layer_norm_eps: f32,
    pub hc_streams: usize,
    pub relu_tanh_clamp: f32,
    pub ssm_heads: usize,
    pub ssm_d_k: usize,
    pub ssm_d_v: usize,
    pub ssm_conv_k: usize,
    pub ssm_householder: usize,
    pub ssm_decay_min: f32,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_top_k: usize,
    pub moe_latent_size: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub router_bias_on_logits: bool,
    /// Use the companion's own Q8_0 token and output matrices.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub separate_mtp_vocab: bool,
    pub layers: Vec<NemoChonkLayer>,
}

impl NemoChonkRules {
    pub fn moe_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.ffn, NemoChonkFfn::MoE { .. }))
            .count()
    }
    pub fn gdp_layers(&self) -> usize {
        self.layers.iter().filter(|l| l.is_gdp).count()
    }
    pub fn attn_layers(&self) -> usize {
        self.layers.iter().filter(|l| !l.is_gdp).count()
    }
    pub fn conv_channels(&self) -> usize {
        self.ssm_heads * (self.ssm_d_k + self.ssm_householder * (self.ssm_d_k + self.ssm_d_v))
    }
    pub fn gdp_state_floats(&self) -> usize {
        self.ssm_heads * self.ssm_d_k * self.ssm_d_v
    }
    pub fn gdp_conv_floats(&self) -> usize {
        (self.ssm_conv_k - 1) * self.conv_channels()
    }
    pub fn kv_row_bytes(&self, head_dim: usize, kv_heads: usize) -> usize {
        kv_heads * head_dim / 32 * 68
    }
    pub fn idx_row_bytes(&self) -> usize {
        self.indexer_dim * 2
    }
    pub fn validate(&self, spec: &ModelSpec) -> Result<()> {
        ensure!(
            self.layers.len() == spec.num_layers && self.context > 0,
            "invalid nemochonk layer count or context"
        );
        ensure!(
            self.hc_streams == 3
                && self.ssm_d_k == 128
                && self.ssm_d_v == 64
                && self.ssm_heads > 0
                && self.ssm_heads <= 256
                && self.ssm_conv_k == 4
                && self.ssm_householder == 3
                && self.indexer_heads > 0
                && self.indexer_dim == 128
                && self.indexer_top_k > 0
                && self.moe_latent_size > 0
                && spec.attention.head_dim == 256
                && spec.attention.kv_heads == 1
                && spec.attention.query_heads == 16
                && spec.ple.is_none()
                && spec.dense_rules.is_none(),
            "unsupported nemochonk geometry"
        );
        ensure!(
            [
                self.rms_norm_eps,
                self.layer_norm_eps,
                self.relu_tanh_clamp,
                self.expert_weights_scale
            ]
            .iter()
            .all(|v| v.is_finite() && *v > 0.)
                && self.ssm_decay_min.is_finite()
                && self.ssm_decay_min <= 0.,
            "invalid nemochonk scalar parameters"
        );
        ensure!(
            !self.separate_mtp_vocab || spec.mtp.is_some(),
            "separate draft vocabulary requires a Nano companion"
        );
        for (l, k) in self.layers.iter().zip(&spec.layer_kinds) {
            let expected = if l.is_gdp {
                LayerKind::DeltaNet
            } else {
                LayerKind::SparseAttention
            };
            ensure!(*k == expected, "nemochonk layer kind mismatch");
        }
        Ok(())
    }
}

fn u64_array(m: &Metadata<'_>, key: &str, len: usize) -> Result<Vec<usize>> {
    let arr = m
        .get(key)?
        .as_array()
        .with_context(|| format!("expected array for {key}"))?;
    ensure!(arr.len() == len, "{key} length mismatch");
    arr.iter()
        .map(|v| {
            let n = v.as_u64().with_context(|| format!("invalid {key} entry"))?;
            Ok(usize::try_from(n)?)
        })
        .collect()
}

pub fn spec(m: Metadata<'_>) -> Result<ModelSpec> {
    let n_layers = m.size("block_count")?;
    let hidden = m.size("embedding_length")?;
    let vocab = m.size("vocab_size")?;
    let context = m.size("context_length")?;
    let heads = m.size("attention.head_count")?;
    let key_dim = m.size("attention.key_length")?;
    let val_dim = m.size("attention.value_length")?;
    ensure!(
        key_dim == val_dim && key_dim == 256,
        "expected head_dim 256"
    );
    let kv_arr = u64_array(&m, "attention.head_count_kv", n_layers)?;
    let ff_arr = u64_array(&m, "feed_forward_length", n_layers)?;
    let exp_ff_arr = u64_array(&m, "expert_feed_forward_length", n_layers)?;
    let n_exp = m.size("expert_count")?;
    let n_used = m.size("expert_used_count")?;
    let n_shared = m.size("expert_shared_count")?;
    let gating = m.size("expert_gating_func")?;
    ensure!(n_shared == 1 && gating == 2, "unsupported nemochonk MoE");
    let bias_space = m
        .get("router_bias_space")?
        .as_str()
        .context("router_bias_space")?;
    ensure!(
        matches!(bias_space, "score" | "logit"),
        "unsupported router_bias_space"
    );
    let expert_weights_norm = m
        .get("expert_weights_norm")?
        .as_bool()
        .context("expert_weights_norm")?;
    let ssm_heads = m.size("ssm.group_count")?;
    let ssm_d_k = m.size("ssm.state_size")?;
    let ssm_dt_rank = m.size("ssm.time_step_rank")?;
    let ssm_inner = m.size("ssm.inner_size")?;
    ensure!(
        ssm_dt_rank == ssm_heads && ssm_inner == ssm_heads * 64,
        "unsupported nemochonk SSM dimensions"
    );
    let ssm_decay_min =
        m.0.get(&format!("{ARCH}.ssm.decay_min"))
            .and_then(|v| v.as_f64())
            .map_or(0., |v| v as f32);
    let mut layers = Vec::with_capacity(n_layers);
    let mut layer_kinds = Vec::with_capacity(n_layers);
    let mut exp_inter = 0usize;
    for i in 0..n_layers {
        let is_gdp = kv_arr[i] == 0;
        ensure!(
            is_gdp || kv_arr[i] == 1,
            "invalid head_count_kv at layer {i}"
        );
        let ffn = if exp_ff_arr[i] > 0 {
            ensure!(ff_arr[i] == 0, "layer {i} has both dense and MoE FFN");
            if exp_inter == 0 {
                exp_inter = exp_ff_arr[i];
            } else {
                ensure!(exp_inter == exp_ff_arr[i], "mixed expert FFN widths");
            }
            NemoChonkFfn::MoE {
                intermediate: exp_ff_arr[i],
            }
        } else if ff_arr[i] > 0 {
            NemoChonkFfn::Dense {
                intermediate: ff_arr[i],
            }
        } else {
            NemoChonkFfn::None
        };
        layers.push(NemoChonkLayer { is_gdp, ffn });
        layer_kinds.push(if is_gdp {
            LayerKind::DeltaNet
        } else {
            LayerKind::SparseAttention
        });
    }
    ensure!(exp_inter > 0, "nemochonk requires MoE layers");
    let tokens = m.tokens("[INST]", "[/INST]")?;
    let vocab_tokens =
        m.0.get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .context("missing vocabulary")?;
    validate_special_tokens(vocab_tokens, &tokens)?;
    let rules = NemoChonkRules {
        context,
        rms_norm_eps: m.float("attention.layer_norm_rms_epsilon")?,
        layer_norm_eps: m.float("attention.layer_norm_epsilon")?,
        hc_streams: m.size("hyper_connection.count")?,
        relu_tanh_clamp: 16.0,
        ssm_heads,
        ssm_d_k,
        ssm_d_v: ssm_inner / ssm_heads,
        ssm_conv_k: m.size("ssm.conv_kernel")?,
        ssm_householder: 3,
        ssm_decay_min,
        indexer_heads: m.size("attention.indexer.head_count")?,
        indexer_dim: m.size("attention.indexer.key_length")?,
        indexer_top_k: m.size("attention.indexer.top_k")?,
        moe_latent_size: m.size("moe_latent_size")?,
        expert_weights_scale: m.float("expert_weights_scale")?,
        expert_weights_norm,
        router_bias_on_logits: bias_space == "logit",
        separate_mtp_vocab: false,
        layers,
    };
    let s = ModelSpec {
        family_id: ID.into(),
        num_layers: n_layers,
        hidden_size: hidden,
        vocab_size: vocab,
        layer_kinds,
        attention: AttentionSpec {
            query_heads: heads,
            kv_heads: 1,
            head_dim: key_dim,
            gated_query: false,
            rope_spec: RopeSpec {
                dimensions: 0,
                base: m.float("rope.freq_base")? as u64,
            },
        },
        ffn: FfnSpec::MoE {
            num_experts: n_exp,
            top_k: n_used,
            expert_intermediate: exp_inter,
            shared_expert: true,
        },
        ple: None,
        mtp: None,
        vision: None,
        special_tokens: SpecialTokens {
            think: Some([THINK_START, THINK_END]),
            tool: Some([TOOL_CALLS, TOOL_ARGS]),
            ..tokens
        },
        dense_rules: None,
        nemochonk_rules: Some(rules),
    };
    s.validate()?;
    Ok(s)
}

pub fn signature(s: &ModelSpec) -> Result<String> {
    Ok(hex::encode(Sha256::digest(serde_json::to_vec(&(
        s,
        NemoChonk.tensors(s)?,
    ))?)))
}

pub struct NemoChonk;
impl FamilySchema for NemoChonk {
    fn resolve(&self, _: &Manifest) -> Result<ModelSpec> {
        anyhow::bail!("direct GGUF only")
    }
    fn tensors(&self, s: &ModelSpec) -> Result<BTreeMap<String, Spec>> {
        s.validate()?;
        let r = s
            .nemochonk_rules
            .as_ref()
            .context("missing nemochonk rules")?;
        let h = s.hidden_size as u64;
        let v = s.vocab_size as u64;
        let ns = r.hc_streams as u64;
        let mut map = BTreeMap::new();
        let mut put = |name: String, role: Role, dims: Vec<u64>| {
            map.insert(name, Spec { role, dims });
        };
        put("token_embd.weight".into(), Role::Decoder, vec![h, v]);
        put("output.weight".into(), Role::Decoder, vec![h, v]);
        put("output_norm.weight".into(), Role::Decoder, vec![h]);
        put("hc_head_read.weight".into(), Role::Decoder, vec![ns]);
        for (i, layer) in r.layers.iter().enumerate() {
            let mut add = |name: &str, role: Role, dims: Vec<u64>| {
                put(format!("blk.{i}.{name}"), role, dims);
            };
            add("attn_norm.weight", Role::Decoder, vec![h]);
            add("hc_attn_read.weight", Role::Decoder, vec![ns]);
            add("hc_attn_write.weight", Role::Decoder, vec![ns]);
            add("hc_attn_mix.weight", Role::Decoder, vec![ns, ns]);
            if layer.is_gdp {
                let sh = r.ssm_heads as u64;
                let dk = r.ssm_d_k as u64 * sh;
                let dv = r.ssm_d_v as u64 * sh;
                let hh = r.ssm_householder as u64;
                add("attn_q.weight", Role::Decoder, vec![h, dk]);
                add("attn_k.weight", Role::Decoder, vec![h, dk * hh]);
                add("attn_v.weight", Role::Decoder, vec![h, dv * hh]);
                add("attn_gate.weight", Role::Decoder, vec![h, dv]);
                add("attn_output.weight", Role::Decoder, vec![dv, h]);
                add(
                    "ssm_conv1d.weight",
                    Role::Decoder,
                    vec![r.ssm_conv_k as u64, dk + hh * (dk + dv)],
                );
                add("ssm_alpha.weight", Role::Decoder, vec![h, sh]);
                add("ssm_beta.weight", Role::Decoder, vec![h, sh * hh]);
                add("ssm_a.weight", Role::Decoder, vec![sh]);
                add("ssm_dt.bias", Role::Decoder, vec![sh]);
                add("ssm_norm.weight", Role::Decoder, vec![dv]);
            } else {
                let q = (s.attention.query_heads * s.attention.head_dim) as u64;
                let kv = (s.attention.kv_heads * s.attention.head_dim) as u64;
                let ih = r.indexer_heads as u64;
                let id = r.indexer_dim as u64;
                add("attn_q.weight", Role::Decoder, vec![h, q]);
                add("attn_k.weight", Role::Decoder, vec![h, kv]);
                add("attn_v.weight", Role::Decoder, vec![h, kv]);
                add("attn_output.weight", Role::Decoder, vec![q, h]);
                add("indexer.q_norm.weight", Role::Decoder, vec![h]);
                add("indexer.q_norm.bias", Role::Decoder, vec![h]);
                add("indexer.k_norm.weight", Role::Decoder, vec![id]);
                add("indexer.k_norm.bias", Role::Decoder, vec![id]);
                add("indexer.attn_q_b.weight", Role::Decoder, vec![h, id * ih]);
                add("indexer.attn_k.weight", Role::Decoder, vec![h, id]);
                add("indexer.proj.weight", Role::Decoder, vec![h, ih]);
            }
            match layer.ffn {
                NemoChonkFfn::None => {}
                NemoChonkFfn::Dense { intermediate } => {
                    let f = intermediate as u64;
                    add("ffn_norm.weight", Role::Decoder, vec![h]);
                    add("hc_ffn_read.weight", Role::Decoder, vec![ns]);
                    add("hc_ffn_write.weight", Role::Decoder, vec![ns]);
                    add("hc_ffn_mix.weight", Role::Decoder, vec![ns, ns]);
                    add("ffn_up.weight", Role::Decoder, vec![h, f]);
                    add("ffn_down.weight", Role::Decoder, vec![f, h]);
                }
                NemoChonkFfn::MoE { intermediate } => {
                    let f = intermediate as u64;
                    let lat = r.moe_latent_size as u64;
                    let e = s.num_experts() as u64;
                    add("ffn_norm.weight", Role::Decoder, vec![h]);
                    add("ffn_pre_exp_norm.weight", Role::Decoder, vec![h]);
                    add("hc_ffn_read.weight", Role::Decoder, vec![ns]);
                    add("hc_ffn_write.weight", Role::Decoder, vec![ns]);
                    add("hc_ffn_mix.weight", Role::Decoder, vec![ns, ns]);
                    add("hc_moe_read.weight", Role::Decoder, vec![ns]);
                    add("ffn_gate_inp.weight", Role::Decoder, vec![h, e]);
                    add("exp_probs_b.bias", Role::Decoder, vec![e]);
                    add("ffn_latent_down.weight", Role::Decoder, vec![h, lat]);
                    add("ffn_latent_up.weight", Role::Decoder, vec![lat, h]);
                    add("ffn_routed_norm.weight", Role::Decoder, vec![lat]);
                    add("ffn_up_exps.weight", Role::Expert, vec![lat, f, e]);
                    add("ffn_down_exps.weight", Role::Expert, vec![f, lat, e]);
                    add("ffn_up_shexp.weight", Role::Decoder, vec![h, f]);
                    add("ffn_down_shexp.weight", Role::Decoder, vec![f, h]);
                }
            }
        }
        if let Some(mtp) = s.mtp {
            ensure!(
                mtp.layers == 1 && s.num_layers == 41,
                "invalid NemoChonk companion"
            );
            map.retain(|name, _| !name.starts_with("blk.40.hc_"));
            if r.separate_mtp_vocab {
                for name in ["token_embd", "output"] {
                    map.insert(
                        format!("blk.40.nextn.{name}.weight"),
                        Spec {
                            role: Role::Decoder,
                            dims: vec![h, v],
                        },
                    );
                }
            }
            for name in ["enorm", "hnorm", "shared_head_norm", "eh_proj"] {
                let dims = if name == "eh_proj" {
                    vec![h * 2, h]
                } else {
                    vec![h]
                };
                map.insert(
                    format!("blk.40.nextn.{name}.weight"),
                    Spec {
                        role: Role::Decoder,
                        dims,
                    },
                );
            }
        }
        Ok(map)
    }
}

#[cfg(test)]
mod tests;
