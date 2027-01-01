//! DFlash2 checkpoints: the pinned BF16 Safetensors directory or one GGUF file.
//! Inspection reads the tensor directory only. The planner budgets its exact
//! size and the loader uploads the same layout.
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use spud_format::{capabilities::dense_type, layout::Encoding};
use spud_reference::{gguf, open_read};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub(super) const HEADER: usize = 8776;
pub(crate) const PINNED_BYTES: usize = 790_317_568;
const CONFIG: &str = "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f";
const ALIGN: usize = 64;

// GGUF name, Safetensors name and dimensions with the contiguous axis first.
type Row = (&'static str, &'static str, &'static [u64]);
const GLOBAL: [Row; 6] = [
    ("fc.weight", "fc.weight", &[10240, 2048]),
    ("enc.output_norm.weight", "hidden_norm.weight", &[2048]),
    ("output_norm.weight", "norm.weight", &[2048]),
    (
        "selector_hidden.weight",
        "candidate_selector.hidden_projection.weight",
        &[2048, 256],
    ),
    (
        "selector_predecessor.weight",
        "candidate_selector.predecessor_codebook",
        &[256, 248320],
    ),
    (
        "selector_successor.weight",
        "candidate_selector.successor_codebook",
        &[256, 248320],
    ),
];
const BLOCK: [Row; 15] = [
    ("attn_norm.weight", "input_layernorm.weight", &[2048]),
    (
        "attn_conv_proj.weight",
        "attention_conv.kernel_projection.weight",
        &[2048, 512],
    ),
    (
        "attn_conv_base",
        "attention_conv.base_kernel",
        &[2048, 2, 2],
    ),
    (
        "ffn_norm.weight",
        "post_attention_layernorm.weight",
        &[2048],
    ),
    (
        "ffn_conv_proj.weight",
        "mlp_conv.kernel_projection.weight",
        &[2048, 512],
    ),
    ("ffn_conv_base", "mlp_conv.base_kernel", &[2048, 2, 2]),
    ("attn_q.weight", "self_attn.q_proj.weight", &[2048, 2048]),
    ("attn_k.weight", "self_attn.k_proj.weight", &[2048, 256]),
    ("attn_v.weight", "self_attn.v_proj.weight", &[2048, 256]),
    (
        "attn_output.weight",
        "self_attn.o_proj.weight",
        &[2048, 2048],
    ),
    ("attn_q_norm.weight", "self_attn.q_norm.weight", &[128]),
    ("attn_k_norm.weight", "self_attn.k_norm.weight", &[128]),
    ("ffn_gate.weight", "mlp.gate_proj.weight", &[2048, 6144]),
    ("ffn_up.weight", "mlp.up_proj.weight", &[2048, 6144]),
    ("ffn_down.weight", "mlp.down_proj.weight", &[6144, 2048]),
];

/// The 81 tensors of the draft graph as (GGUF name, graph name, dimensions).
pub(super) fn table() -> Vec<(String, String, &'static [u64])> {
    let blocks = (0..5).flat_map(|i| {
        BLOCK.map(|(gguf, name, dims)| {
            (
                format!("blk.{i}.{gguf}"),
                format!("layers.{i}.{name}"),
                dims,
            )
        })
    });
    let global = GLOBAL.map(|(gguf, name, dims)| (gguf.into(), name.into(), dims));
    global.into_iter().chain(blocks).collect()
}

/// One tensor in the file and in the draft's device allocation.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Slot {
    pub stored: Encoding,
    /// Matrices keep their stored encoding. Norms and base kernels are BF16.
    pub loaded: Encoding,
    pub dims: &'static [u64],
    pub offset: u64,
    pub len: usize,
    pub start: usize,
    pub size: usize,
}

#[derive(serde::Deserialize)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [usize; 2],
}

pub(crate) struct Source {
    pub(super) file: File,
    /// The Safetensors checkpoint is verified against its digest on load.
    pub(super) pinned: bool,
    pub(super) slots: BTreeMap<String, Slot>,
    pub(super) bytes: usize,
}

impl Source {
    pub(crate) fn inspect(path: &Path) -> Result<Self> {
        if path.is_dir() {
            Self::safetensors(path)
        } else {
            Self::gguf(path).with_context(|| format!("DFlash2 GGUF {}", path.display()))
        }
    }

    /// Content digest for profile identity. The weights stay unloaded.
    pub(crate) fn digest(&self) -> Result<String> {
        let mut file = self.file.try_clone()?;
        let position = file.stream_position()?;
        file.seek(SeekFrom::Start(0))?;
        let mut hash = Sha256::new();
        let mut chunk = vec![0; 1 << 20];
        loop {
            let n = file.read(&mut chunk)?;
            if n == 0 {
                break;
            }
            hash.update(&chunk[..n]);
        }
        // The clone shares the original's file position.
        file.seek(SeekFrom::Start(position))?;
        Ok(hex::encode(hash.finalize()))
    }

    pub(crate) fn weight_bytes(&self) -> u64 {
        self.bytes as u64
    }

    fn safetensors(directory: &Path) -> Result<Self> {
        let mut config = Vec::new();
        File::open(directory.join("config.json"))
            .context("DFlash2 needs a GGUF file or a directory with config.json")?
            .take(65536)
            .read_to_end(&mut config)?;
        ensure!(
            hex::encode(Sha256::digest(&config)) == CONFIG,
            "expected RadixArk config at revision 162f0a55"
        );
        let mut file = open_read(&directory.join("model.safetensors"))?;
        let data = HEADER + 8;
        ensure!(
            file.metadata()?.len() == (PINNED_BYTES + data) as u64,
            "wrong DFlash2 file size"
        );
        let mut header = vec![0; data];
        file.read_exact(&mut header)?;
        ensure!(u64::from_le_bytes(header[..8].try_into()?) == HEADER as u64);
        let mut tensors: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&header[8..])?;
        tensors.remove("__metadata__");
        let mut slots = BTreeMap::new();
        for (_, name, dims) in table() {
            let value = tensors
                .remove(&name)
                .with_context(|| format!("missing DFlash2 tensor {name}"))?;
            let t: Tensor = serde_json::from_value(value)?;
            let [start, end] = t.data_offsets;
            ensure!(
                t.dtype == "BF16"
                    && t.shape.iter().rev().eq(dims)
                    && start.is_multiple_of(8)
                    && end <= PINNED_BYTES
                    && start < end
                    && (end - start) as u64 == dims.iter().product::<u64>() * 2,
                "invalid DFlash2 tensor {name}"
            );
            let slot = Slot {
                stored: Encoding::BF16,
                loaded: Encoding::BF16,
                dims,
                offset: (data + start) as u64,
                len: end - start,
                start,
                size: end - start,
            };
            slots.insert(name, slot);
        }
        ensure!(tensors.is_empty(), "unexpected DFlash2 tensors");
        Ok(Self {
            file,
            pinned: true,
            slots,
            bytes: PINNED_BYTES,
        })
    }

    fn gguf(path: &Path) -> Result<Self> {
        let mut file = open_read(path)?;
        let length = file.metadata()?.len();
        let dir = gguf::read(std::io::BufReader::new(&file), length, check)?;
        let entries = dir
            .entries
            .into_iter()
            .map(|e| (e.name, e.encoding, e.dims, e.offset, e.bytes));
        let (slots, bytes) = place(entries.collect())?;
        file.seek(SeekFrom::Start(0))?;
        Ok(Self {
            file,
            pinned: false,
            slots,
            bytes,
        })
    }
}

/// The graph's geometry is compiled in, so every value must agree.
pub(super) fn check(meta: &gguf::Metadata) -> Result<()> {
    ensure!(
        meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash"),
        "expected general.architecture = dflash"
    );
    let get = |key: &str| {
        meta.get(&format!("dflash.{key}"))
            .with_context(|| format!("missing dflash.{key}"))
    };
    for (key, expected) in [
        ("block_count", 5),
        ("embedding_length", 2048),
        ("feed_forward_length", 6144),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("attention.sliding_window", super::HISTORY as u64),
        ("block_size", 8),
        ("conv_kernel_size", 2),
        ("conv_group_size", 16),
        ("selector_rank", 256),
        ("selector_top_k", 16),
    ] {
        let value = get(key)?;
        ensure!(
            value.as_u64() == Some(expected),
            "unsupported dflash.{key} = {value}, expected {expected}"
        );
    }
    for (key, expected) in [
        ("rope.freq_base", 1e7f32),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        let value = get(key)?;
        ensure!(
            value.as_f64().is_some_and(|v| v as f32 == expected),
            "unsupported dflash.{key} = {value}, expected {expected}"
        );
    }
    if let Ok(value) = get("logit_scale") {
        ensure!(value.as_f64() == Some(1.), "unsupported dflash.logit_scale");
    }
    ensure!(
        *get("target_layers")? == serde_json::json!(super::QWEN_TAPS.layers),
        "unsupported dflash.target_layers"
    );
    ensure!(
        *get("attention.causal")? == true,
        "expected causal draft attention"
    );
    if let Some(id) = meta.get("tokenizer.ggml.mask_token_id") {
        ensure!(
            id.as_u64() == Some(u64::from(super::weights::MASK)),
            "unsupported DFlash2 mask token {id}"
        );
    }
    Ok(())
}

type Entry = (String, Encoding, Vec<u64>, u64, u64);

/// Validate completeness and shapes, then assign aligned device offsets.
pub(super) fn place(entries: Vec<Entry>) -> Result<(BTreeMap<String, Slot>, usize)> {
    let mut entries: BTreeMap<_, _> = entries.into_iter().map(|e| (e.0.clone(), e)).collect();
    let mut slots = BTreeMap::new();
    let mut end = 0usize;
    for (gguf, name, dims) in table() {
        let (_, stored, actual, offset, bytes) = entries
            .remove(&gguf)
            .with_context(|| format!("missing DFlash2 tensor {gguf}"))?;
        ensure!(
            actual == dims,
            "{gguf}: expected dimensions {dims:?}, found {actual:?}"
        );
        let matrix = dims.len() == 2;
        ensure!(
            dense_type(stored).is_some_and(|kind| matrix || kind <= 2),
            "{gguf}: unsupported encoding {stored:?}"
        );
        ensure!(
            bytes == stored.bytes(dims)?,
            "{gguf}: invalid encoded length {bytes} for {stored:?}"
        );
        let loaded = if matrix { stored } else { Encoding::BF16 };
        let size = usize::try_from(loaded.bytes(dims)?)?;
        let start = end.next_multiple_of(ALIGN);
        end = start + size;
        let slot = Slot {
            stored,
            loaded,
            dims,
            offset,
            len: usize::try_from(bytes)?,
            start,
            size,
        };
        slots.insert(name, slot);
    }
    ensure!(
        entries.is_empty(),
        "unexpected DFlash2 tensor {}",
        entries.keys().next().map_or("", String::as_str)
    );
    Ok((slots, end))
}
