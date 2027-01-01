//! Canonical v2 schema. Graph order and names are part of the wire digest.
use super::*;
use crate::graph::{ROWS, TABLE, VOCAB};
/// Dimensions of the v2 Qwen4 routing tables. The wire map uses u8 IDs.
pub const LAYERS: usize = 40;
pub const EXPERTS: usize = 256;
pub const TOP_K: usize = 8;

pub fn graph(features: Features) -> BTreeMap<String, Spec> {
    use Role::*;
    let mut specs = BTreeMap::new();
    let mut add = |name: String, role, dims: &[u64]| {
        let old = specs.insert(
            name,
            Spec {
                role,
                dims: dims.to_vec(),
            },
        );
        assert!(old.is_none());
    };
    add(TABLE.into(), Ple, &[128, ROWS]);
    for name in ["token_embd", "output"] {
        add(format!("{name}.weight"), Decoder, &[2048, VOCAB]);
    }
    add("output_hc_down.weight".into(), Decoder, &[8192, 256]);
    add("output_hc_norm.weight".into(), Decoder, &[8192]);
    add("output_hc_up.weight".into(), Decoder, &[256, 8192]);
    for i in 0..(40 + u32::from(features.mtp)) {
        let mut layer = |name: &str, dims: &[u64]| {
            let role = if i == 40 {
                Mtp
            } else if name.ends_with("_exps.weight") {
                Expert
            } else {
                Decoder
            };
            add(format!("blk.{i}.{name}"), role, dims);
        };
        layer("ffn_gate_inp.weight", &[2048, 256]);
        layer("ffn_gate_inp_shexp.weight", &[2048]);
        for (name, a, b) in [("gate", 2048, 512), ("up", 2048, 512), ("down", 512, 2048)] {
            layer(&format!("ffn_{name}_exps.weight"), &[a, b, 256]);
            layer(&format!("ffn_{name}_shexp.weight"), &[a, b]);
        }
        for sub in ["attn", "ffn"] {
            layer(&format!("hc_{sub}_norm.weight"), &[8192]);
            layer(&format!("hc_{sub}_down_inject.weight"), &[8192, 260]);
            layer(&format!("hc_{sub}_up.weight"), &[256, 8192]);
        }
        if i == 40 || i % 4 == 3 {
            layer("attn_q.weight", &[2048, 8192]);
            layer("attn_output.weight", &[4096, 2048]);
            for side in ["k", "v"] {
                layer(&format!("attn_{side}.weight"), &[2048, 512]);
            }
            for side in ["k", "q"] {
                layer(&format!("attn_{side}_norm.weight"), &[256]);
                layer(&format!("indexer.{side}_norm.weight"), &[128]);
            }
            layer("indexer.k_proj.weight", &[2048, 128]);
            layer("indexer.q_proj.weight", &[2048, 512]);
        } else {
            layer("ssm_a", &[32]);
            layer("ssm_beta_alpha.weight", &[2048, 64]);
            layer("ssm_conv1d.weight", &[4, 8192]);
            layer("ssm_dt.bias", &[32]);
            layer("ssm_norm.weight", &[128]);
            layer("ssm_out.weight", &[4096, 2048]);
            layer("attn_qkv_gate.weight", &[2048, 12288]);
        }
        if i == 1 {
            layer("ple_conv1d.weight", &[4, 8192]);
            layer("ple_key.weight", &[2048, 8192]);
            layer("ple_value.weight", &[2048, 2048]);
            for part in ["conv", "key", "query"] {
                layer(&format!("ple_norm_{part}.weight"), &[8192]);
            }
        }
        if i == 40 {
            layer("nextn.eh_proj.weight", &[4096, 2048]);
            layer("nextn.enorm.weight", &[2048]);
            layer("nextn.hnorm.weight", &[8192]);
            layer("nextn.hc_head_down.weight", &[8192, 256]);
            layer("nextn.hc_head_norm.weight", &[8192]);
            layer("nextn.hc_head_up.weight", &[256, 8192]);
        }
    }
    if features.vision {
        for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
            add(name.into(), Vision, &[16, 16, 3, 1152]);
        }
        add("v.patch_embd.bias".into(), Vision, &[1152]);
        add("v.position_embd.weight".into(), Vision, &[1152, 2304]);
        for (name, n) in [("mm.0", 4608), ("mm.2", 2048)] {
            add(format!("{name}.bias"), Vision, &[n]);
            add(format!("{name}.weight"), Vision, &[4608, n]);
        }
        for kind in ["weight", "bias"] {
            add(format!("v.post_ln.{kind}"), Vision, &[1152]);
        }
        for i in 0..27 {
            for (name, input, output) in [
                ("ln1", 0, 1152),
                ("ln2", 0, 1152),
                ("attn_qkv", 1152, 3456),
                ("attn_out", 1152, 1152),
                ("ffn_up", 1152, 4304),
                ("ffn_down", 4304, 1152),
            ] {
                let base = format!("v.blk.{i}.{name}");
                add(format!("{base}.bias"), Vision, &[output]);
                let pair = [input, output];
                add(
                    format!("{base}.weight"),
                    Vision,
                    &pair[usize::from(input == 0)..],
                );
            }
        }
    }
    specs
}

pub struct Qwen4;
impl FamilySchema for Qwen4 {
    fn resolve(&self, m: &Manifest) -> Result<ModelSpec> {
        ensure!(m.spec.is_none(), "v2 Qwen4 shape overrides are forbidden");
        let ple = m.ple.as_ref().context("missing Qwen4 PLE hash")?;
        ple.validate()?;
        crate::graph::validate_assets(&m.tokenizer)?;
        ensure!(
            m.required == crate::requirements(m.features),
            "unknown or inconsistent required features"
        );
        ensure!(
            m.graph_sha256 == crate::graph_signature(m.features, ple)?,
            "graph signature mismatch"
        );
        Ok(spec(m.features))
    }
    fn tensors(&self, s: &ModelSpec) -> Result<BTreeMap<String, Spec>> {
        Ok(graph(Features {
            mtp: s.mtp.is_some(),
            vision: s.vision.is_some(),
        }))
    }
}
pub fn spec(features: Features) -> ModelSpec {
    ModelSpec {
        family_id: crate::graph::MODEL.into(),
        num_layers: LAYERS,
        hidden_size: 2048,
        vocab_size: VOCAB as usize,
        layer_kinds: (0..LAYERS)
            .map(|i| {
                if i % 4 == 3 {
                    LayerKind::SparseAttention
                } else {
                    LayerKind::DeltaNet
                }
            })
            .collect(),
        attention: AttentionSpec {
            query_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            gated_query: true,
            rope_spec: RopeSpec {
                dimensions: 64,
                base: 10_000_000,
            },
        },
        ffn: FfnSpec::MoE {
            num_experts: EXPERTS,
            top_k: TOP_K,
            expert_intermediate: 512,
            shared_expert: true,
        },
        ple: Some(PleSpec {
            rows: ROWS,
            width: 128,
        }),
        mtp: features.mtp.then_some(MtpSpec { layers: 1 }),
        vision: features.vision.then_some(VisionSpec { max_tokens: 256 }),
        dense_rules: None,
        nemochonk_rules: None,
        special_tokens: SpecialTokens {
            bos: Some(248044),
            eos: 248046,
            start: 248045,
            end: 248046,
            think: Some([248068, 248069]),
            tool: Some([248058, 248059]),
        },
    }
}
