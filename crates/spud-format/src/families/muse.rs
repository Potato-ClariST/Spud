//! Adjacent RoPE on sliding layers, global layers use NoPE.
use super::transformer::Metadata;
use super::*;
use crate::graph::Assets;
use serde_json::Value;
pub const ARCH: &str = "muse-glimmer";
pub const ID: &str = "muse-glimmer-30b-v1";
pub const BOS: u32 = 200000;
pub const EOS: u32 = 200001;
pub const EOM: u32 = 200007;
pub const EOT: u32 = 200008;
pub const START: u32 = 200022;
pub const MESSAGE: u32 = 200023;

pub fn spec(m: Metadata<'_>) -> Result<ModelSpec> {
    let dim = m.size("attention.key_length")?;
    ensure!(dim == m.size("attention.value_length")?);
    let layer = TransformerLayer {
        dim,
        rotary: dim,
        heads: m.size("attention.head_count")?,
        kv: m.size("attention.head_count_kv")?,
        base: m.float("rope.freq_base")?,
        scale: 1. / (dim as f32).sqrt(),
        frequencies: false,
        tied_kv: false,
    };
    let schedule = m
        .get("attention.sliding_window_pattern")?
        .as_array()
        .context("missing schedule")?;
    ensure!(schedule.len() <= 4096);
    let positions = schedule
        .iter()
        .map(|v| {
            if v == true {
                PositionEncoding::AdjacentRope
            } else {
                PositionEncoding::NoPe
            }
        })
        .collect();
    m.spec(
        ID,
        m.tokens("<|start|>", "<|eot|>")?,
        TransformerGraph {
            layers: vec![layer; schedule.len()],
            tied: false,
            gelu: false,
            embedding_scale: 1.,
            layer_scale: false,
            normalize_values: false,
        },
        positions,
        1e-8,
        m.float("logit_scale")?,
        true,
    )
}

pub fn validate_assets(tok: &Assets) -> Result<()> {
    let get = |k: &str| {
        tok.get(k)
            .with_context(|| format!("missing token asset {k}"))
    };
    ensure!(
        get("model")? == "gpt2"
            && get("pre")? == "llama4"
            && get("add_bos_token")? == true
            && get("add_sep_token")? == false,
        "incompatible llama4 BPE"
    );
    let tokens = get("tokens")?.as_array().context("missing tokens")?;
    let types = get("token_type")?
        .as_array()
        .context("missing token types")?;
    let merges = get("merges")?.as_array().context("missing merges")?;
    ensure!(
        tokens.len() > MESSAGE as usize
            && types.len() == tokens.len()
            && !merges.is_empty()
            && tokens.iter().chain(merges).all(Value::is_string)
            && types
                .iter()
                .enumerate()
                .all(|(i, v)| *v == if i < 200000 { 1 } else { 3 }),
        "invalid Muse vocabulary"
    );
    for (k, id) in [
        ("bos_token_id", BOS),
        ("eos_token_id", EOS),
        ("eot_token_id", EOT),
        ("padding_token_id", 200018),
    ] {
        ensure!(*get(k)? == id, "invalid {k}");
    }
    for (id, value) in [
        (BOS, "<|begin_of_text|>"),
        (EOS, "<|end_of_text|>"),
        (EOM, "<|eom|>"),
        (EOT, "<|eot|>"),
        (START, "<|start|>"),
        (MESSAGE, "<|message|>"),
    ] {
        ensure!(tokens[id as usize] == value, "invalid control token {id}");
    }
    ensure!(get("chat_template")?.is_string());
    Ok(())
}

#[test]
fn missing_message_delimiter_is_invalid() {
    let mut tokens = vec!["a"; MESSAGE as usize];
    for (id, s) in [
        (BOS, "<|begin_of_text|>"),
        (EOS, "<|end_of_text|>"),
        (EOM, "<|eom|>"),
        (EOT, "<|eot|>"),
        (START, "<|start|>"),
    ] {
        tokens[id as usize] = s;
    }
    let types: Vec<_> = (0..MESSAGE)
        .map(|id| if id < 200000 { 1 } else { 3 })
        .collect();
    let assets = serde_json::from_value(serde_json::json!({
        "model":"gpt2", "pre":"llama4", "add_bos_token":true,"add_sep_token":false,
        "bos_token_id":BOS,"eos_token_id":EOS,"eot_token_id":EOT,"padding_token_id":200018,
        "tokens":tokens,"token_type":types,"merges":["a b"],"chat_template":""
    }))
    .unwrap();
    assert!(validate_assets(&assets).is_err());
}
