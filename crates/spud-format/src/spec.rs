//! Model geometry is data. Kernel support is a separate runtime check.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
pub type ExpertId = u16;
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    pub family_id: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layer_kinds: Vec<LayerKind>,
    pub attention: AttentionSpec,
    pub ffn: FfnSpec,
    pub ple: Option<PleSpec>,
    pub mtp: Option<MtpSpec>,
    pub vision: Option<VisionSpec>,
    pub special_tokens: SpecialTokens,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dense_rules: Option<DenseRules>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nemochonk_rules: Option<crate::families::nemochonk::NemoChonkRules>,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum LayerKind {
    SparseAttention,
    SlidingWindowAttention { window: usize },
    GlobalAttention,
    DeltaNet,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct AttentionSpec {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub gated_query: bool,
    pub rope_spec: RopeSpec,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct RopeSpec {
    pub dimensions: usize,
    pub base: u64,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum FfnSpec {
    Dense {
        intermediate: usize,
    },
    MoE {
        num_experts: usize,
        top_k: usize,
        expert_intermediate: usize,
        shared_expert: bool,
    },
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct PleSpec {
    pub rows: u64,
    pub width: usize,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct MtpSpec {
    pub layers: usize,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct VisionSpec {
    pub max_tokens: usize,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SpecialTokens {
    pub bos: Option<u32>,
    pub eos: u32,
    pub start: u32,
    pub end: u32,
    pub think: Option<[u32; 2]>,
    pub tool: Option<[u32; 2]>,
}
/// Additional arithmetic for pre/post-normalized decoders. Old v2
/// specifications omit these fields and retain their original wire digest.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DenseRules {
    pub context: usize,
    pub graph: TransformerGraph,
    pub positions: Vec<PositionEncoding>,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub norm_offset: f32,
    pub normalize_embedding: bool,
    pub qk_norm: bool,
    pub gate: AttentionGate,
    pub logit_scale: f32,
    pub logit_softcap: f32,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum PositionEncoding {
    /// Split the rotary prefix in half. The trailing channels stay in place.
    NeoX,
    /// Split the whole head in half and use its width for frequency spacing.
    ProportionalNeoX,
    AdjacentRope,
    NoPe,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum AttentionGate {
    None,
    SeparateSigmoid,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransformerGraph {
    pub layers: Vec<TransformerLayer>,
    pub tied: bool,
    pub gelu: bool,
    pub embedding_scale: f32,
    pub layer_scale: bool,
    pub normalize_values: bool,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct TransformerLayer {
    pub heads: usize,
    pub kv: usize,
    pub dim: usize,
    pub rotary: usize,
    pub base: f32,
    pub scale: f32,
    pub frequencies: bool,
    pub tied_kv: bool,
}
impl TransformerLayer {
    pub fn row_bytes(self) -> usize {
        self.kv * self.dim / 32 * 68
    }
}
impl ModelSpec {
    pub fn num_experts(&self) -> usize {
        match self.ffn {
            FfnSpec::Dense { .. } => 0,
            FfnSpec::MoE { num_experts, .. } => num_experts,
        }
    }
    pub fn top_k(&self) -> usize {
        match self.ffn {
            FfnSpec::Dense { .. } => 0,
            FfnSpec::MoE { top_k, .. } => top_k,
        }
    }
    pub fn compact_experts(&self) -> bool {
        (1..=256).contains(&self.num_experts())
    }
    pub fn expert_count(&self) -> usize {
        if let Some(r) = &self.nemochonk_rules {
            r.moe_layers() * self.num_experts()
        } else {
            self.num_layers * self.num_experts()
        }
    }
    pub fn is_nemochonk(&self) -> bool {
        self.nemochonk_rules.is_some()
    }
    pub fn validate(&self) -> Result<()> {
        let a = self.attention;
        ensure!(
            (1..=4096).contains(&self.num_layers) && self.layer_kinds.len() == self.num_layers,
            "inconsistent layer schedule"
        );
        ensure!(
            (1..=1 << 20).contains(&self.hidden_size) && (1..=1 << 24).contains(&self.vocab_size),
            "invalid model dimensions"
        );
        ensure!(
            (1..=4096).contains(&a.query_heads)
                && a.kv_heads > 0
                && a.query_heads.is_multiple_of(a.kv_heads)
                && (2..=4096).contains(&a.head_dim)
                && a.rope_spec.dimensions.is_multiple_of(2)
                && a.rope_spec.dimensions <= a.head_dim
                && a.rope_spec.base > 1,
            "invalid attention geometry"
        );
        ensure!(
            !self
                .layer_kinds
                .contains(&LayerKind::SlidingWindowAttention { window: 0 }),
            "zero attention window"
        );
        if let Some(r) = &self.dense_rules {
            ensure!(
                r.positions.len() == self.num_layers
                    && r.graph.layers.len() == self.num_layers
                    && r.graph.embedding_scale.is_finite()
                    && r.graph.layers.iter().all(|l| (1..=4096).contains(&l.heads)
                        && l.kv > 0
                        && l.heads.is_multiple_of(l.kv)
                        && (l.heads / l.kv).is_power_of_two()
                        && matches!(l.dim, 64 | 128 | 256 | 512)
                        && l.rotary <= l.dim
                        && l.rotary.is_multiple_of(2)
                        && l.base.is_finite()
                        && l.base > 1.
                        && l.scale.is_finite()
                        && l.scale > 0.)
                    && r.context > 0
                    && matches!(self.ffn, FfnSpec::Dense { .. })
                    && self.ple.is_none()
                    && [
                        r.rms_norm_eps,
                        r.post_norm_eps,
                        r.logit_scale,
                        r.logit_softcap
                    ]
                    .iter()
                    .all(|v| v.is_finite() && *v > 0.)
                    && r.norm_offset.is_finite(),
                "invalid dense execution rules"
            );
        }
        if let Some(r) = &self.nemochonk_rules {
            r.validate(self)?;
        }
        let width = match self.ffn {
            FfnSpec::MoE {
                num_experts,
                top_k,
                expert_intermediate,
                ..
            } => {
                ensure!(
                    (1..=65536).contains(&num_experts) && (1..=num_experts).contains(&top_k),
                    "invalid expert geometry"
                );
                expert_intermediate
            }
            FfnSpec::Dense { intermediate } => intermediate,
        };
        ensure!((1..=1 << 22).contains(&width), "invalid FFN width");
        let t = self.special_tokens;
        ensure!(
            t.start != t.end
                && [t.start, t.end, t.eos]
                    .into_iter()
                    .chain(t.bos)
                    .chain(t.think.into_iter().flatten())
                    .chain(t.tool.into_iter().flatten())
                    .all(|id| (id as usize) < self.vocab_size),
            "invalid special ID"
        );
        Ok(())
    }
    pub fn is_qwen4(&self) -> bool {
        self.family_id == crate::graph::MODEL
    }
}
