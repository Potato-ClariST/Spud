//! Composable tensor roles and the legacy v2 Qwen4 API.
pub use crate::families::qwen4::graph;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const MODEL: &str = "qwen4-35b-a3b-v1";
pub const TABLE: &str = "per_layer_token_embd.weight";
pub const VOCAB: u64 = 248320;
pub const ROWS: u64 = 160003584;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Decoder,
    Expert,
    Ple,
    Mtp,
    Vision,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Spec {
    pub role: Role,
    pub dims: Vec<u64>,
}

#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq, Eq)]
pub struct Features {
    pub mtp: bool,
    pub vision: bool,
}

pub type Assets = BTreeMap<String, Value>;

pub fn validate_assets(assets: &Assets) -> Result<()> {
    let get = |key: &str| {
        assets
            .get(key)
            .with_context(|| format!("missing tokenizer asset {key}"))
    };
    let array = |key: &str| {
        get(key)?
            .as_array()
            .with_context(|| format!("expected array for {key}"))
    };
    let tokens = array("tokens")?;
    let types = array("token_type")?;
    let merges = array("merges")?;
    ensure!(
        tokens.len() == VOCAB as usize
            && types.len() == tokens.len()
            && tokens.iter().all(Value::is_string)
            && types.iter().all(Value::is_u64),
        "invalid Qwen4 vocabulary or token types"
    );
    ensure!(
        !merges.is_empty() && merges.iter().all(Value::is_string),
        "invalid BPE merges"
    );
    for (i, token) in [
        (248044, "<|endoftext|>"),
        (248045, "<|im_start|>"),
        (248046, "<|im_end|>"),
        (248053, "<|vision_start|>"),
        (248054, "<|vision_end|>"),
        (248056, "<|image_pad|>"),
        (248057, "<|video_pad|>"),
    ] {
        ensure!(
            tokens[i] == token,
            "wrong special token at {i}, expected {token}"
        );
    }
    ensure!(
        get("model")? == "gpt2" && get("pre")? == "qwen4",
        "expected Qwen4 BPE tokenizer"
    );
    ensure!(
        get("eos_token_id")? == 248046 && get("padding_token_id")? == 248044,
        "unexpected tokenizer end or padding ID"
    );
    if let Some(id) = assets.get("bos_token_id") {
        ensure!(id == 248044, "unexpected BOS token ID");
    }
    ensure!(
        get("chat_template")?
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "missing chat template"
    );
    Ok(())
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PleHash {
    pub multipliers: [u64; 3],
    pub offsets: [u64; 16],
    pub sizes: [u64; 16],
}

impl PleHash {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.multipliers.iter().all(|m| *m > 1 && m % 2 == 1)
                && self
                    .multipliers
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    == 3,
            "invalid PLE hash multipliers"
        );
        let mut rows = 0;
        for (i, (&offset, &size)) in self.offsets.iter().zip(&self.sizes).enumerate() {
            ensure!(
                offset == rows && (10_000_000..=ROWS).contains(&size) && size % 2 == 1,
                "invalid PLE head {i} offset or size"
            );
            rows += size;
        }
        ensure!(
            rows.next_multiple_of(512) == ROWS,
            "invalid PLE vocabulary size"
        );
        Ok(())
    }
}
