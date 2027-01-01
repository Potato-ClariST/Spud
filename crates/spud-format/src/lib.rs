//! Spud pack contract, independent of the checkpoint importer and GPU runtime.
pub mod capabilities;
pub mod families;
pub mod graph;
pub mod spec;
pub use spec::*;
pub mod layout;

mod inventory;
pub use inventory::Inventory;
mod stream;
pub use stream::sha256_stream;
pub use stream::{encode, read_with_digest, read_with_resources, verify, verify_ple, verify_v2};

use anyhow::{Context, Result, ensure};
use graph::{Assets, Features, MODEL, PleHash, Role, graph};
use layout::{Encoding, Layout, PAGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom, Write};

const MAGIC: &[u8; 8] = b"SPUDPACK";
pub const MAJOR: u16 = 2;
const MINOR: u16 = 0;
const MAX_MANIFEST: u64 = 64 << 20;
pub const PLE_EXTENSION: &str = "spudple";

// Resource names come from the format, never from a publisher-supplied path.
#[derive(Clone, Copy)]
pub struct RequiredFile<'a> {
    pub extension: &'static str,
    tensor: &'a Tensor,
}

impl<'a> RequiredFile<'a> {
    fn ple(tensors: &'a [Tensor]) -> Result<Self> {
        let mut tables = tensors.iter().filter(|t| t.role == Role::Ple);
        let tensor = tables.next().context("missing PLE")?;
        ensure!(
            tables.next().is_none()
                && tensor.name == graph::TABLE
                && tensor.layout == Layout::Ple4096
                && tensor.offset == 0,
            "invalid PLE resource"
        );
        Ok(Self {
            extension: PLE_EXTENSION,
            tensor,
        })
    }

    fn check_length(self, actual: u64) -> Result<()> {
        ensure!(
            actual == self.tensor.stored_bytes,
            "wrong .{} length",
            self.extension
        );
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub label: String,
    pub sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub role: Role,
    pub encoding: Encoding,
    pub layout: Layout,
    pub source: usize,
    pub offset: u64,
    pub stored_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub model: String,
    pub converter: String,
    pub features: Features,
    pub required: Vec<String>,
    pub graph_sha256: String,
    pub sources: Vec<Source>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple: Option<PleHash>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub ple_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<ModelSpec>,
    pub tokenizer: Assets,
    pub tensors: Vec<Tensor>,
}

pub fn graph_signature(features: Features, ple: &PleHash) -> Result<String> {
    let data = serde_json::to_vec(&(MODEL, features, graph(features), ple))?;
    Ok(hex::encode(Sha256::digest(data)))
}

pub fn requirements(features: Features) -> Vec<String> {
    let mut required = vec![
        "qwen4-35b-a3b-v1".into(),
        "ple4096".into(),
        "block_le".into(),
    ];
    if features.mtp {
        required.push("mtp-v1".into());
    }
    if features.vision {
        required.push("vision-v1".into());
    }
    required
}

pub fn page(n: u64) -> Result<u64> {
    n.checked_next_multiple_of(PAGE as u64)
        .context("alignment overflow")
}

fn valid_digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

impl Manifest {
    pub fn required_files(&self) -> Result<Vec<RequiredFile<'_>>> {
        if self.model == MODEL || self.ple.is_some() {
            ensure!(self.ple.is_some(), "missing Qwen4 PLE");
            return Ok(vec![RequiredFile::ple(&self.tensors)?]);
        }
        ensure!(
            !self.tensors.iter().any(|t| t.role == Role::Ple),
            "unexpected PLE table"
        );
        Ok(vec![])
    }
    pub fn model_spec(&self) -> Result<ModelSpec> {
        families::schema(&self.model)?.resolve(self)
    }

    pub fn validate(&self, offset: u64) -> Result<()> {
        let spec = self.model_spec()?;
        spec.validate()?;
        self.required_files()?;
        ensure!(
            (if self.ple.is_none() {
                self.ple_sha256.is_empty()
            } else {
                valid_digest(&self.ple_sha256)
            }) && !self.sources.is_empty()
                && self.sources.iter().all(|s| valid_digest(&s.sha256)),
            "invalid input digest"
        );
        Inventory::validate_tensors(&spec, &self.tensors)?;
        let mut end = PAGE as u64;
        for t in &self.tensors {
            ensure!(
                t.source < self.sources.len() && valid_digest(&t.sha256),
                "invalid provenance for {}",
                t.name
            );
            let ple = t.role == Role::Ple;
            if ple {
                ensure!(t.offset == 0, "PLE must start at offset 0");
            } else {
                ensure!(
                    t.offset == page(end)?,
                    "noncanonical or overlapping offset for {}",
                    t.name
                );
                end = t
                    .offset
                    .checked_add(t.stored_bytes)
                    .context("range overflow")?;
            }
        }
        ensure!(
            page(end)? == offset,
            "manifest offset does not follow tensor data"
        );
        Ok(())
    }
}

/// Append the directory, then fill in the fixed header on an unpublished file.
pub fn finish(writer: &mut (impl Write + Seek), manifest: &Manifest) -> Result<()> {
    let offset = page(writer.stream_position()?)?;
    manifest.validate(offset)?;
    let data = serde_json::to_vec(manifest)?;
    let length = data.len() as u64;
    ensure!(length <= MAX_MANIFEST, "manifest too large");
    writer.seek(SeekFrom::Start(offset))?;
    writer.write_all(&data)?;
    writer.rewind()?;
    writer.write_all(MAGIC)?;
    writer.write_all(&MAJOR.to_le_bytes())?;
    writer.write_all(&MINOR.to_le_bytes())?;
    writer.write_all(&[0; 4])?;
    writer.write_all(&offset.to_le_bytes())?;
    writer.write_all(&length.to_le_bytes())?;
    writer.write_all(&Sha256::digest(&data))?;
    writer.flush()?;
    Ok(())
}

/// Validate the envelope, graph and all ranges without reading tensor payloads.
pub fn read_manifest(file: &mut (impl Read + Seek)) -> Result<Manifest> {
    Ok(read_manifest_digest(file)?.0)
}

fn read_manifest_digest(file: &mut (impl Read + Seek)) -> Result<(Manifest, [u8; 32])> {
    file.rewind()?;
    let mut header = [0u8; 64];
    file.read_exact(&mut header)?;
    ensure!(&header[..8] == MAGIC, "invalid Spud pack magic");
    ensure!(
        u16::from_le_bytes([header[8], header[9]]) == MAJOR,
        "unsupported pack major version {} (expected {MAJOR}). Reconvert from GGUF with spud-pack convert",
        u16::from_le_bytes([header[8], header[9]])
    );
    ensure!(
        header[10..12] == MINOR.to_le_bytes(),
        "unsupported pack minor version"
    );
    ensure!(header[12..16] == [0; 4], "unknown pack flags");
    let mut reserved = [0u8; PAGE - 64];
    file.read_exact(&mut reserved)?;
    ensure!(reserved.iter().all(|&b| b == 0), "nonzero header padding");
    let offset = u64::from_le_bytes(header[16..24].try_into()?);
    let length = u64::from_le_bytes(header[24..32].try_into()?);
    let eof = file.seek(SeekFrom::End(0))?;
    ensure!(
        offset >= PAGE as u64 && length <= MAX_MANIFEST && offset.checked_add(length) == Some(eof),
        "invalid manifest bounds"
    );
    file.seek(SeekFrom::Start(offset))?;
    let mut data = vec![0; length as usize];
    file.read_exact(&mut data)?;
    let digest: [u8; 32] = Sha256::digest(&data).into();
    ensure!(digest == header[32..], "manifest checksum mismatch");
    let manifest: Manifest = serde_json::from_slice(&data)?;
    manifest.validate(offset)?;
    Ok((manifest, digest))
}

#[cfg(test)]
mod tests;

pub mod staging;
