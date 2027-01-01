//! Upload of an inspected draft checkpoint. No remote Python code or
//! tokenizer supplied by the checkpoint is executed.
use super::{source::*, *};
use sha2::{Digest, Sha256};
use spud_format::{capabilities::dense_type, layout::Encoding};
use std::{
    collections::HashMap,
    io::{Read, Seek, SeekFrom},
};

pub(super) const STAGE: usize = 8 << 20;
pub(super) const MASK: u32 = 248077;
const MODEL: &str = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d";

/// Reserved IDs have padded labels in the target GGUF. The draft reads its
/// numeric mask from the target embedding, never by text.
pub(super) fn check_mask(
    assets: &spud_reference::gguf::Metadata,
    enc: Encoding,
    row: &[u8],
) -> Result<()> {
    let id = MASK as usize;
    let entry = |key: &str| assets.get(key).and_then(|values| values.get(id));
    ensure!(
        entry("tokens").is_some_and(|v| v == "[PAD248077]")
            && entry("token_type").is_some_and(|v| v == 5)
            && assets.get("padding_token_id").is_some_and(|v| v == 248044),
        "unexpected reserved mask mapping"
    );
    let (elements, bytes) = enc.block();
    ensure!(
        dense_type(enc).is_some()
            && 2048usize.is_multiple_of(elements)
            && row.len() == 2048 / elements * bytes,
        "unsupported DFlash2 embedding {enc:?}"
    );
    let mut values = [0f32; 2048];
    for (block, out) in row
        .chunks_exact(bytes)
        .zip(values.chunks_exact_mut(elements))
    {
        spud_reference::quant::block(enc, block, out)?;
    }
    ensure!(
        values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v != 0.),
        "invalid target mask embedding"
    );
    Ok(())
}

fn target(rt: &Runtime, pack: &Model) -> Result<()> {
    let table = rt.weights.global.get("token_embd.weight");
    let enc = rt.weights.global.encoding("token_embd.weight");
    let row = usize::try_from(enc.bytes(&[2048])?)?;
    ensure!(
        table.size() == VOCAB as usize * row,
        "wrong DFlash2 embedding table size"
    );
    let mut mask = vec![0u8; row];
    table.part(MASK as usize * row, row).read(&mut mask)?;
    check_mask(&pack.inventory.tokenizer, enc, &mask)
}

/// Norms, base kernels and other small tensors as BF16, rounded to even.
pub(super) fn to_bf16(enc: Encoding, src: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(src.len());
    for value in src.chunks_exact(enc.block().1) {
        let mut x = [0f32];
        spud_reference::quant::block(enc, value, &mut x)?;
        let bits = x[0].to_bits();
        let bits = (bits.saturating_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
        ensure!(
            x[0].is_finite() && f32::from_bits(u32::from(bits) << 16).is_finite(),
            "nonfinite DFlash2 weight"
        );
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(out)
}

pub(super) fn load(
    rt: &mut Runtime,
    pack: &Model,
    source: &Source,
) -> Result<HashMap<String, linear::Weight>> {
    target(rt, pack)?;
    let slab = rt.gpu.alloc(source.bytes)?;
    if source.pinned {
        pinned(source, slab)?;
    } else {
        quantized(source, slab)?;
    }
    source
        .slots
        .iter()
        .map(|(name, slot)| {
            let data = slab.part(slot.start, slot.size);
            let weight = linear::Weight::new(name, data, slot.loaded, slot.dims)?;
            Ok((name.clone(), weight))
        })
        .collect()
}

fn pinned(source: &Source, slab: Span) -> Result<()> {
    let mut file = &source.file;
    file.seek(SeekFrom::Start(0))?;
    let mut header = [0; HEADER + 8];
    file.read_exact(&mut header)?;
    let mut digest = Sha256::new();
    digest.update(header);
    let mut buf = vec![0u8; STAGE];
    for offset in (0..source.bytes).step_by(STAGE) {
        let part = &mut buf[..STAGE.min(source.bytes - offset)];
        file.read_exact(part)?;
        digest.update(&*part);
        slab.part(offset, part.len()).upload(part)?;
    }
    // This also pins the complete table of names, shapes, dtypes and offsets
    // before the first tensor view can be used by a kernel.
    ensure!(
        hex::encode(digest.finalize()) == MODEL,
        "DFlash2 checkpoint checksum mismatch"
    );
    Ok(())
}

fn quantized(source: &Source, slab: Span) -> Result<()> {
    let mut file = &source.file;
    let mut buf = vec![0u8; STAGE];
    for (name, slot) in &source.slots {
        file.seek(SeekFrom::Start(slot.offset))?;
        // Also checks norms and base kernels already stored as BF16.
        if slot.dims.len() != 2 {
            let part = &mut buf[..slot.len];
            file.read_exact(part)?;
            let bytes = to_bf16(slot.stored, part).with_context(|| name.clone())?;
            slab.part(slot.start, slot.size).upload(&bytes)?;
            continue;
        }
        for offset in (0..slot.len).step_by(STAGE) {
            let part = &mut buf[..STAGE.min(slot.len - offset)];
            file.read_exact(part)?;
            slab.part(slot.start + offset, part.len()).upload(part)?;
        }
    }
    Ok(())
}
