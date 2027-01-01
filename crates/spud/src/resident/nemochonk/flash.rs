//! Nano adapters for tlwu BF16 and TensorFold-compatible SWIM GGUF.
//! This adapter owns the checkpoint layout and the target mixer numbering.
//! The draft computation and the verified-prefix protocol are shared.
use super::*;
use crate::resident::{
    auxiliary::Weights,
    dflash::{
        direct::{Flash, Geometry},
        direct_gguf::Draft,
    },
};
use sha2::{Digest, Sha256};
use spud_format::{families::nemochonk::NemoChonkFfn, layout::Encoding};
use std::{
    io::{Read, Seek},
    path::Path,
};

const SHAPE: Geometry = Geometry {
    width: 3072,
    ff: 6144,
    layers: 5,
    vocab: 262144,
    heads: 16,
    kv: 2,
    theta: 10000.,
    eps: 1e-6,
    causal: true,
    candidates: 32,
    block: 16,
    conv: 2,
    window: 2048,
    global: None,
};
const CONFIG: &str = "4503db6fc925dc2df52ffd43067e93304b526c1e0c46a9d72ca1ab7c77bba2d3";
const HEADER: &str = "3f600731e4d24c9d8a92ceb00e586015a0c7c49b532bb7680154143df7c0a158";
const WEIGHTS: &str = "928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53";
const BYTES: usize = 1_119_685_744;
const HEADER_LEN: usize = 8808;
// Only the small normalization and convolution vectors expand to float.
const VECTORS: usize = 322_048;
const MATRICES: usize = BYTES - 8 - HEADER_LEN - VECTORS;
fn draft_bytes(q8: bool, taps: usize) -> u64 {
    let matrices = if q8 { MATRICES / 64 * 34 } else { MATRICES };
    (matrices + 2 * VECTORS + SHAPE.bytes(SHAPE.window, taps)) as u64
}
const READOUTS: [usize; 5] = [5, 21, 39, 57, 72];
const MASK: u32 = 999;

/// Each GGUF block has a sequence mixer and sometimes a second FFN mixer.
/// The final index denotes the normalized model readout after the trunk.
fn taps(spec: &ModelSpec) -> Result<Vec<usize>> {
    let r = spec
        .nemochonk_rules
        .as_ref()
        .context("Nano DFlash2 requires a Nano target")?;
    ensure!(
        spec.mtp.is_none()
            && spec.hidden_size == SHAPE.width
            && spec.vocab_size == SHAPE.vocab
            && spec.num_layers == 40
            && r.layers.len() == 40,
        "incompatible Nano target"
    );
    let mut readout = 0;
    let mut result = vec![];
    for (i, l) in r.layers.iter().enumerate() {
        if READOUTS.contains(&readout) {
            result.push(i);
        }
        readout += 1 + usize::from(!matches!(l.ffn, NemoChonkFfn::None));
    }
    ensure!(
        result.len() == 4 && readout == READOUTS[4],
        "incompatible target mixer order"
    );
    result.push(spec.num_layers);
    Ok(result)
}
fn check(path: &Path) -> Result<std::fs::File> {
    let mut cfg = spud_reference::open_read(&path.join("config.json"))?;
    let mut bytes = vec![0; 1234];
    ensure!(
        cfg.metadata()?.len() == bytes.len() as u64,
        "unexpected Nano DFlash2 config size"
    );
    cfg.read_exact(&mut bytes)?;
    ensure!(
        hex::encode(Sha256::digest(&bytes)) == CONFIG,
        "expected tlwu Nano DFlash2 config at 9ab9d4aa"
    );
    let file = spud_reference::open_read(&path.join("model.safetensors"))?;
    ensure!(
        file.metadata()?.len() == BYTES as u64,
        "unexpected Nano DFlash2 checkpoint size"
    );
    Ok(file)
}
// SWIM numbers pre-attention readouts by GGUF block, unlike the
// mixer indices of the tlwu safetensors. Its last block is global NoPE.
fn swim(path: &Path, source: &dyn WeightSource, ctx: usize, rows: usize) -> Result<Draft> {
    let spec = source.spec();
    ensure!(
        spec.is_nemochonk()
            && spec.num_layers == 40
            && spec.mtp.is_none()
            && (3..=1048576).contains(&ctx),
        "expected a 40-block Nano text target"
    );
    let shape = Geometry {
        ff: 12288,
        heads: 24,
        kv: 8,
        causal: false,
        conv: 4,
        window: 4096,
        global: Some(ctx),
        ..SHAPE
    };
    Draft::inspect(
        Weights::open(path)?,
        source,
        shape,
        rows,
        &[1, 11, 20, 30, 40],
        MASK,
    )
}
pub(crate) fn configure(
    path: &Path,
    source: &dyn WeightSource,
    limits: &mut Limits,
    q8: bool,
) -> Result<()> {
    ensure!(
        limits.mmproj.is_none()
            && limits.nc_mtp.is_none()
            && !limits.lookup()
            && limits.prefill_chunk >= 3
            && limits.ctx >= 3,
        "Nano DFlash2 needs a text target, at least three rows, and no other draft"
    );
    if path.is_file() {
        ensure!(!q8, "--dflash-q8 requires a Nano BF16 directory");
        let ctx = usize::try_from(limits.ctx)?;
        let rows = if limits.auto_tile && !limits.profile.active() {
            8192
        } else {
            usize::try_from(limits.prefill_chunk)?
        }
        .min(ctx)
        .min(8192);
        limits.draft_gpu = swim(path, source, ctx, rows)?.bytes as u64;
        limits.nc_capture = rows;
    } else {
        let layers = taps(source.spec())?;
        check(path)?;
        limits.draft_gpu = draft_bytes(q8, layers.len());
        limits.nc_capture = 0;
    }
    limits.nc_draft = Some(path.to_owned());
    Ok(())
}

fn key(name: &str) -> Result<String> {
    let base = name.trim_end_matches(".weight");
    if let Some(s) = base.strip_prefix("layers.") {
        let (i, role) = s.split_once('.').context("invalid layer tensor")?;
        let role = match role {
            "attention_conv.base_kernel" => "attn_conv_base",
            "attention_conv.kernel_projection" => "attn_conv_proj",
            "mlp_conv.base_kernel" => "ffn_conv_base",
            "mlp_conv.kernel_projection" => "ffn_conv_proj",
            "input_layernorm" => "attn_norm",
            "post_attention_layernorm" => "ffn_norm",
            "self_attn.k_norm" => "attn_k_norm",
            "self_attn.q_norm" => "attn_q_norm",
            "self_attn.q_proj" => "attn_q",
            "self_attn.k_proj" => "attn_k",
            "self_attn.v_proj" => "attn_v",
            "self_attn.o_proj" => "attn_output",
            "mlp.down_proj" => "ffn_down",
            "mlp.gate_proj" => "ffn_gate",
            "mlp.up_proj" => "ffn_up",
            _ => anyhow::bail!("unsupported draft field {name}"),
        };
        Ok(format!("blk.{i}.{role}"))
    } else {
        Ok(match base {
            "fc" => "fc",
            "hidden_norm" => "enc.output_norm",
            "norm" => "output_norm",
            "candidate_selector.predecessor_codebook" => "selector_predecessor",
            "candidate_selector.successor_codebook" => "selector_successor",
            "candidate_selector.hidden_projection" => "selector_hidden",
            _ => anyhow::bail!("unsupported draft field {name}"),
        }
        .to_owned())
    }
}
#[derive(serde::Deserialize)]
struct Tensor {
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

pub(super) fn load(
    path: &Path,
    gpu: &mut Gpu,
    source: &dyn WeightSource,
    ctx: usize,
    rows: usize,
    reserved: u64,
) -> Result<Flash> {
    if rows > 0 {
        let draft = swim(path, source, ctx, rows)?;
        ensure!(
            draft.bytes as u64 == reserved,
            "Nano GGUF draft budget changed"
        );
        let flash = draft.load(gpu)?;
        eprintln!("Nano SWIM taps {:?}, {} GPU bytes", flash.taps(), reserved);
        return Ok(flash);
    }
    let spec = source.spec();
    let before = gpu.bytes;
    let layers = taps(spec)?;
    let mut file = check(path)?;
    let mut header = vec![0u8; 8 + HEADER_LEN];
    file.read_exact(&mut header)?;
    ensure!(
        header[..8] == (HEADER_LEN as u64).to_le_bytes()
            && hex::encode(Sha256::digest(&header[8..])) == HEADER,
        "unexpected tlwu Nano DFlash2 layout"
    );
    let mut table: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header[8..])?;
    table.remove("__metadata__");
    let mut items = vec![];
    for (name, value) in table {
        let tensor: Tensor = serde_json::from_value(value)?;
        items.push((key(&name)?, tensor));
    }
    items.sort_unstable_by_key(|(_, t)| t.data_offsets[0]);
    let mut w = HashMap::new();
    let mut digest = Sha256::new();
    digest.update(&header);
    let mut buf = vec![0u8; 4 << 20];
    let q8 = reserved == draft_bytes(true, layers.len());
    ensure!(
        q8 || reserved == draft_bytes(false, layers.len()),
        "unexpected Nano BF16 draft budget"
    );
    let mut packed = if q8 {
        vec![0u8; buf.len() / 64 * 34]
    } else {
        vec![]
    };
    for (name, t) in items {
        let [start, end] = t.data_offsets;
        ensure!(file.stream_position()? as usize == header.len() + start);
        let expand = name.ends_with("_norm") || name.ends_with("_base");
        let bytes = end - start;
        let data = gpu.alloc(if expand {
            bytes * 2
        } else if q8 {
            ensure!(
                t.shape.len() == 2 && t.shape[1].is_multiple_of(32) && bytes.is_multiple_of(64)
            );
            bytes / 64 * 34
        } else {
            bytes
        })?;
        for at in (0..bytes).step_by(buf.len()) {
            let len = (bytes - at).min(buf.len());
            let b = &mut buf[..len];
            file.read_exact(b)?;
            digest.update(&*b);
            if expand {
                let f: Vec<_> = b
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&x| f32::from_bits((u16::from_le_bytes(x) as u32) << 16))
                    .collect();
                data.part(at * 2, len * 2).upload(&f)?;
            } else if q8 {
                let dest = &mut packed[..len / 64 * 34];
                super::super::dflash::direct::pack_q8(b, dest)?;
                data.part(at / 64 * 34, dest.len()).upload(dest)?;
            } else {
                data.part(at, len).upload(b)?;
            }
        }
        let m = Matrix {
            data,
            k: *t.shape.last().unwrap(),
            n: t.shape[0],
            enc: if expand {
                Encoding::F32
            } else if q8 {
                Encoding::Q8_0
            } else {
                Encoding::BF16
            },
        };
        ensure!(w.insert(name, m).is_none());
    }
    ensure!(
        hex::encode(digest.finalize()) == WEIGHTS && w.len() == 81,
        "Nano draft payload does not match 9ab9d4aa"
    );
    let f = Flash::allocate(gpu, SHAPE, w, layers, MASK, super::super::dflash::HISTORY)?;
    ensure!(
        (gpu.bytes - before) as u64 == reserved,
        "Nano draft GPU budget mismatch"
    );
    eprintln!("Nano DFlash2 taps {:?}, {} GPU bytes", f.taps(), reserved);
    Ok(f)
}

impl Runtime {
    pub(in crate::resident) fn propose(
        &self,
        anchor: u32,
        masks: usize,
        compact: bool,
    ) -> Result<Vec<u32>> {
        self.flash.as_ref().context("no Nano draft")?.propose(
            &self.gpu,
            self.globals["token_embd"],
            self.globals["output"],
            self.position,
            anchor,
            (masks, compact),
        )
    }
}
