//! Data-only preflight for the public RadixArk Qwen4 DFlash2 profile.
//! A matching configuration alone cannot establish draft weight compatibility.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use spud_format::graph::Assets;
use std::{fs::File, io::Read, path::Path};

pub fn inspect(path: &Path, assets: &Assets) -> Result<Value> {
    let mut bytes = Vec::new();
    File::open(path)?.take(1_048_577).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 1_048_576, "DFlash2 config exceeds 1 MiB");
    let cfg: Value = serde_json::from_slice(&bytes).context("invalid DFlash2 config JSON")?;
    let mut report = check(&cfg, &assets["tokens"][248077])?;
    report["config_sha256"] = hex::encode(Sha256::digest(&bytes)).into();
    Ok(report)
}

fn check(cfg: &Value, mask: &Value) -> Result<Value> {
    let mut expected = json!({
        "architectures":["DFlash2DraftModel"],"hidden_size":2048,"vocab_size":248320,
        "draft_vocab_size":248320,"num_hidden_layers":5,"num_attention_heads":16,
        "num_key_value_heads":2,"head_dim":128,"sliding_window":2048,
        "use_sliding_window":true,"is_causal":true,"has_embed_tokens":false,
        "block_size":8,"dtype":"bfloat16","max_position_embeddings":1048576
    });
    let mut draft = json!({
        "block_size":8,"target_layer_ids":[19,23,27,31,35],"mask_token_id":248077,
        "mask_token":"<|MASK|>","selector_top_k":16,"selector_rank":256,
        "conv_kernel_size":2,"conv_group_size":16,"attention_mode":"gqa"
    });
    // Keep the first mismatch deterministic when the chat build enables
    // serde_json's preserve_order feature for tool schemas in this workspace.
    expected.sort_all_objects();
    draft.sort_all_objects();
    for (name, profile, actual) in [
        ("config", &expected, cfg),
        ("dflash_config", &draft, &cfg["dflash_config"]),
    ] {
        for (key, value) in profile.as_object().unwrap() {
            ensure!(
                actual[key] == *value,
                "unsupported DFlash2 {name}.{key}, expected {value}"
            );
        }
    }
    Ok(json!({
        "profile":"radixark-qwen4-35b-a3b-bf16","config_checked":true,
        "block_size":8,"proposals":7,"target_layers":draft["target_layer_ids"],
        "mask_id":248077,"mask_label_matches":mask==&draft["mask_token"],
        "weights_checked":false,"execution_supported":false
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_mtp_and_incompatible_draft_width() {
        assert!(
            check(
                &json!({"architectures":["Qwen4MoeForConditionalGeneration"]}),
                &Value::Null
            )
            .is_err()
        );
        assert!(
            check(
                &json!({"architectures":["DFlash2DraftModel"],"block_size":4}),
                &Value::Null
            )
            .unwrap_err()
            .to_string()
            .contains("block_size")
        );
    }
}
