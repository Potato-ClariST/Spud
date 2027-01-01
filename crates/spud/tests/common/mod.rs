use anyhow::Result;
use serde_json::json;
use spud_format::{
    families::{FamilySchema, dense},
    graph::{Features, Role},
    layout::{Encoding, Layout, PAGE},
    *,
};
use std::{
    fs::File,
    io::{Seek, SeekFrom, Write},
    path::Path,
};

pub fn write_model(path: &Path, preferred: u8) -> Result<()> {
    let spec = ModelSpec {
        family_id: dense::ID.into(),
        num_layers: 2,
        hidden_size: 512,
        vocab_size: 512,
        layer_kinds: vec![
            LayerKind::SlidingWindowAttention { window: 8 },
            LayerKind::GlobalAttention,
        ],
        attention: AttentionSpec {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 64,
            gated_query: false,
            rope_spec: RopeSpec {
                dimensions: 64,
                base: 10000,
            },
        },
        ffn: FfnSpec::Dense { intermediate: 128 },
        ple: None,
        mtp: None,
        vision: None,
        dense_rules: None,
        nemochonk_rules: None,
        special_tokens: SpecialTokens {
            bos: None,
            eos: 511,
            start: 510,
            end: 511,
            think: None,
            tool: None,
        },
    };
    let mut tokens: Vec<String> = (0..512).map(|i| format!("<reserved_{i}>")).collect();
    let mut types = vec![3; 512];
    let mut escape = 256..;
    for b in 0..=255u8 {
        let c = match b {
            33..=126 | 161..=172 | 174..=255 => b as u32,
            _ => escape.next().unwrap(),
        };
        tokens[b as usize] = char::from_u32(c).unwrap().to_string();
        types[b as usize] = 1;
    }
    tokens[256] = "ab".into();
    tokens[257] = "bc".into();
    types[256] = 1;
    types[257] = 1;
    tokens[510] = "<|im_start|>".into();
    tokens[511] = "<|im_end|>".into();
    let tokenizer = serde_json::from_value(json!({"pre":"chatml","model":"gpt2",
        "tokens":tokens,"token_type":types,"merges":["b c","a b"],"eos_token_id":511}))?;
    let mut out = File::create_new(path)?;
    out.write_all(&[0; PAGE])?;
    let mut tensors = vec![];
    for (name, shape) in dense::DenseGqa.tensors(&spec)? {
        let offset = page(out.stream_position()?)?;
        out.seek(SeekFrom::Start(offset))?;
        let stored_bytes = Encoding::F32.bytes(&shape.dims)?;
        let mut data = Vec::with_capacity(stored_bytes as usize);
        for i in 0..stored_bytes as usize / 4 {
            let v: f32 = match name.as_str() {
                "token_embd.weight" => {
                    if i % 512 == 0 {
                        1.
                    } else {
                        (i % 17) as f32 * 0.001
                    }
                }
                "output.weight" => {
                    if i == preferred as usize * 512 {
                        1.
                    } else {
                        0.
                    }
                }
                _ if shape.dims.len() == 1 => 1.,
                _ if i % shape.dims[0] as usize == i / shape.dims[0] as usize => 0.01,
                _ => 0.,
            };
            data.extend_from_slice(&v.to_le_bytes());
        }
        let mut t = Tensor {
            name,
            role: Role::Decoder,
            encoding: Encoding::F32,
            layout: Layout::DenseLe,
            source: 0,
            offset,
            stored_bytes,
            dims: shape.dims,
            sha256: String::new(),
        };
        assert_eq!(encode(&mut t, &mut data.as_slice(), &mut out)?, None);
        tensors.push(t);
    }
    let manifest = Manifest {
        model: dense::ID.into(),
        converter: "synthetic".into(),
        features: Features {
            vision: false,
            mtp: false,
        },
        required: vec![dense::ID.into(), "block_le".into()],
        graph_sha256: dense::signature(&spec)?,
        sources: vec![Source {
            label: "fixture".into(),
            sha256: "a".repeat(64),
        }],
        ple: None,
        ple_sha256: String::new(),
        spec: Some(spec),
        tokenizer,
        tensors,
    };
    finish(&mut out, &manifest)
}
pub struct Fixture(pub std::path::PathBuf);
impl Fixture {
    pub fn new() -> Result<Self> {
        // Multiple tests in the same process can observe the same Windows
        // clock tick. Each test must exclusively own its fixture directory.
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "spud-dense-{}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        std::fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
