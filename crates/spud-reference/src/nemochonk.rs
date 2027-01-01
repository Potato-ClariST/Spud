//! Companion GGUF wiring follows llama.cpp PR 35028 (MIT) and Mistral
//! NemoChonk Nano params.json. Only the one-layer Q8_0 release is supported.
use super::*;
use sha2::{Digest, Sha256};
use spud_format::{
    LayerKind, MtpSpec, Source,
    families::nemochonk::{NemoChonkFfn, NemoChonkLayer},
};

// Only the target formats the conversation. The draft consumes the
// target's token IDs, so its vocabulary and control IDs must agree.
fn compatible_vocab(
    target: &spud_format::graph::Assets,
    draft: &spud_gguf::gguf::Metadata,
) -> Result<()> {
    for key in [
        "model",
        "pre",
        "tokens",
        "token_type",
        "merges",
        "bos_token_id",
        "eos_token_id",
        "unknown_token_id",
        "padding_token_id",
        "add_bos_token",
        "add_eos_token",
    ] {
        let value = target
            .get(key)
            .with_context(|| format!("missing Nano tokenizer {key}"))?;
        ensure!(
            draft.get(&format!("tokenizer.ggml.{key}")) == Some(value),
            "Nano companion tokenizer mismatch for {key}"
        );
    }
    Ok(())
}

impl Model {
    /// Consume the model so no partially attached graph can escape on error.
    pub fn with_nc_mtp(mut self, path: &Path) -> Result<Self> {
        let s = &self.spec;
        ensure!(
            s.is_nemochonk()
                && s.num_layers == 40
                && s.mtp.is_none()
                && s.hidden_size == 3072
                && s.vocab_size == 262144
                && s.num_experts() == 512
                && s.top_k() == 10,
            "expected NemoChonk Nano target"
        );
        let r = s.nemochonk_rules.as_ref().unwrap();
        ensure!(r.indexer_heads == 4 && r.moe_latent_size == 768 && r.indexer_top_k == 2048);
        let file = spud_gguf::inputs::open_read(path)?;
        let size = file.metadata()?.len();
        let dir = spud_gguf::gguf::read(std::io::BufReader::new(&file), size, |meta| {
            ensure!(
                meta.get("general.architecture")
                    .is_some_and(|v| v == "nemochonk")
                    && meta.get("nemochonk.block_count").is_some_and(|v| v == 41)
                    && meta
                        .get("nemochonk.nextn_predict_layers")
                        .is_some_and(|v| v == 1),
                "not a NemoChonk Nano companion"
            );
            Ok(())
        })?;
        ensure!(dir.entries.len() == 29, "invalid companion inventory");
        let separate = (
            self.tensor("token_embd.weight")?.encoding,
            self.tensor("output.weight")?.encoding,
        ) != (Encoding::Q8_0, Encoding::Q8_0);
        if separate {
            compatible_vocab(&self.inventory.tokenizer, &dir.meta)?;
        }
        let start = self.inventory.tensors.len();
        let source = self.inventory.sources.len();
        let mut buffer = vec![0u8; 8 << 20];
        let mut heads = 0;
        for mut e in dir.entries {
            if matches!(e.name.as_str(), "token_embd.weight" | "output.weight") {
                let target = self.tensor(&e.name)?;
                ensure!(
                    e.encoding == Encoding::Q8_0
                        && e.dims == target.dims
                        && e.bytes == e.encoding.bytes(&e.dims)?,
                    "invalid companion {}",
                    e.name
                );
                heads += 1;
                if separate {
                    // Keep the original target matrices. The two private
                    // tensors participate in normal placement and budgeting.
                    e.name = format!("blk.40.nextn.{}", e.name);
                } else {
                    ensure!(e.bytes == target.stored_bytes);
                    let mut a = Sha256::new();
                    let mut b = Sha256::new();
                    let mut off = 0;
                    while off < e.bytes {
                        let n = buffer.len().min((e.bytes - off) as usize);
                        let part = &mut buffer[..n];
                        self.read_range(target.offset + off, part)?;
                        a.update(&*part);
                        crate::shards::read_exact_at(&file, e.offset + off, part)?;
                        b.update(&*part);
                        off += n as u64;
                    }
                    let digest = a.finalize();
                    ensure!(
                        digest == b.finalize(),
                        "companion {} differs from target",
                        e.name
                    );
                    eprintln!("NemoChonk shared {} sha256={}", e.name, hex::encode(digest));
                    continue;
                }
            } else {
                ensure!(e.name.starts_with("blk.40."), "unexpected companion tensor");
            }
            let role = if e.name.ends_with("_exps.weight") {
                Role::Expert
            } else {
                Role::Decoder
            };
            let tensor = Tensor {
                name: e.name,
                dims: e.dims,
                encoding: e.encoding,
                role,
                layout: Layout::for_tensor(e.encoding, false),
                source,
                offset: e.offset,
                stored_bytes: e.bytes,
                sha256: String::new(),
            };
            spud_format::capabilities::nemochonk_kind(&(&tensor).into())?;
            self.inventory.tensors.push(tensor);
        }
        ensure!(heads == 2);
        self.spec
            .nemochonk_rules
            .as_mut()
            .unwrap()
            .separate_mtp_vocab = separate;
        self.spec.num_layers += 1;
        self.spec.layer_kinds.push(LayerKind::SparseAttention);
        self.spec
            .nemochonk_rules
            .as_mut()
            .unwrap()
            .layers
            .push(NemoChonkLayer {
                is_gdp: false,
                ffn: NemoChonkFfn::MoE { intermediate: 4096 },
            });
        self.spec.mtp = Some(MtpSpec { layers: 1 });
        Inventory::validate_tensors(&self.spec, &self.inventory.tensors)?;
        let Main::Gguf(shards) = &mut self.main else {
            anyhow::bail!("companion requires GGUF")
        };
        Arc::get_mut(shards)
            .context("busy target shards")?
            .append(file, &mut self.inventory.tensors[start..])?;
        self.inventory.sources.push(Source {
            label: "nc-mtp".into(),
            sha256: String::new(),
        });
        for (i, t) in self.inventory.tensors.iter().enumerate().skip(start) {
            self.indices.insert(t.name.clone(), i);
        }
        Ok(self)
    }
}

#[test]
fn nano_private_heads_require_matching_token_ids() {
    use serde_json::json;
    let target: spud_format::graph::Assets = serde_json::from_value(json!({
        "model":"gpt2", "pre":"tekken-num3", "tokens":["a","b"], "token_type":[1,1],
        "merges":["a b"], "bos_token_id":1, "eos_token_id":2, "unknown_token_id":0,
        "padding_token_id":11, "add_bos_token":true, "add_eos_token":false,
        "chat_template":"target"
    }))
    .unwrap();
    let mut draft: spud_gguf::gguf::Metadata = target
        .iter()
        .filter(|(k, _)| k.as_str() != "chat_template")
        .map(|(k, v)| (format!("tokenizer.ggml.{k}"), v.clone()))
        .collect();
    draft.insert("tokenizer.chat_template".into(), json!("other"));
    compatible_vocab(&target, &draft).unwrap();
    for (key, other) in [
        ("tokens", json!(["b", "a"])),
        ("merges", json!(["b a"])),
        ("eos_token_id", json!(4)),
    ] {
        let key = format!("tokenizer.ggml.{key}");
        let prior = draft.insert(key.clone(), other).unwrap();
        assert!(compatible_vocab(&target, &draft).is_err());
        draft.remove(&key);
        assert!(compatible_vocab(&target, &draft).is_err());
        draft.insert(key, prior);
    }
}
