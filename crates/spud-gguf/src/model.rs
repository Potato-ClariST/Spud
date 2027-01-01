use crate::gguf::Metadata;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use spud_format::graph::{Assets, PleHash, validate_assets};

pub const ARCHITECTURE: &str = "qwen4exp";

pub struct Config {
    pub architecture: &'static str,
    pub mtp: bool,
    pub tokenizer: Assets,
    pub ple: Option<PleHash>,
}

fn expect(meta: &Metadata, key: &str, expected: Value) -> Result<()> {
    let got = meta
        .get(key)
        .with_context(|| format!("missing metadata {key}"))?;
    ensure!(got == &expected, "incompatible {key}, expected {expected}");
    Ok(())
}

pub fn projector(meta: &Metadata) -> Result<()> {
    expect(meta, "general.architecture", json!("clip"))?;
    expect(meta, "general.type", json!("mmproj"))?;
    expect(meta, "clip.projector_type", json!("qwen3vl_merger"))?;
    expect(meta, "clip.has_vision_encoder", json!(true))?;
    expect(meta, "clip.use_gelu", json!(true))?;
    for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
        expect(meta, key, json!([0.5, 0.5, 0.5]))?;
    }
    for (key, value) in [
        ("projection_dim", 2048),
        ("embedding_length", 1152),
        ("image_size", 768),
        ("patch_size", 16),
        ("block_count", 27),
        ("spatial_merge_size", 2),
        ("attention.head_count", 16),
        ("feed_forward_length", 4304),
    ] {
        expect(meta, &format!("clip.vision.{key}"), json!(value))?;
    }
    Ok(())
}

pub fn config(meta: &mut Metadata) -> Result<Config> {
    expect(meta, "general.architecture", json!(ARCHITECTURE))?;
    ensure!(
        meta.get("qwen4exp.attention.layer_norm_rms_epsilon")
            .and_then(Value::as_f64)
            .is_some_and(|n| n as f32 == 1.0e-6_f32),
        "missing or incompatible RMS normalization epsilon"
    );
    let mtp = match meta.get("qwen4exp.nextn_predict_layers") {
        None => false,
        Some(v) => {
            ensure!(v == 0 || v == 1, "invalid MTP layer count");
            v == 1
        }
    };
    let layers = 40 + usize::from(mtp);
    for (key, value) in [
        ("block_count", layers),
        ("embedding_length", 2048),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("expert_feed_forward_length", 512),
        ("expert_shared_feed_forward_length", 512),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.time_step_rank", 32),
        ("ssm.inner_size", 4096),
        ("full_attention_interval", 4),
        ("rope.dimension_count", 64),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8),
        ("ple.conv_kernel", 4),
        ("ple.eos_token_id", 248044),
        ("ple.image_token_id", 248056),
        ("embedding_length_per_layer_input", 128),
        ("context_length", 1048576),
    ] {
        expect(meta, &format!("qwen4exp.{key}"), json!(value))?;
    }
    expect(meta, "qwen4exp.ple.layers", json!([1]))?;
    expect(
        meta,
        "qwen4exp.rope.dimension_sections",
        json!([11, 11, 10, 0]),
    )?;
    expect(meta, "qwen4exp.rope.freq_base", json!(10000000.0))?;
    let recurrent: Vec<_> = (0..layers).map(|i| i < 40 && i % 4 != 3).collect();
    let ratios: Vec<_> = recurrent.iter().map(|r| if *r { 0 } else { 4 }).collect();
    expect(
        meta,
        "qwen4exp.attention.recurrent_layers",
        json!(recurrent),
    )?;
    expect(meta, "qwen4exp.attention.compress_ratios", json!(ratios))?;
    let take = |key: &str| {
        meta.get(key)
            .cloned()
            .with_context(|| format!("missing {key}"))
    };
    let ple = PleHash {
        multipliers: serde_json::from_value(take("qwen4exp.ple.layer_multipliers")?)
            .context("PLE layer multipliers")?,
        offsets: serde_json::from_value(take("qwen4exp.ple.head_offsets")?)
            .context("PLE head offsets")?,
        sizes: serde_json::from_value(take("qwen4exp.ple.head_vocab_sizes")?)
            .context("PLE head sizes")?,
    };
    ple.validate()?;
    let tokenizer = tokenizer(meta);
    validate_assets(&tokenizer)?;
    Ok(Config {
        architecture: ARCHITECTURE,
        mtp,
        ple: Some(ple),
        tokenizer,
    })
}

pub fn tokenizer(meta: &mut Metadata) -> Assets {
    let mut tokenizer = Assets::new();
    for (key, value) in std::mem::take(meta) {
        if let Some(name) = key.strip_prefix("tokenizer.ggml.") {
            tokenizer.insert(name.into(), value);
        } else if key == "tokenizer.chat_template" {
            tokenizer.insert("chat_template".into(), value);
        }
    }
    tokenizer
}
