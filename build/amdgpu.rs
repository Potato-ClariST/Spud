//! Read AMDGPU code-object metadata from ELF64 notes, independent of LLVM's
//! diagnostic output format. Only little-endian AMDGPU is supported.
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
struct Metadata {
    #[serde(rename = "amdhsa.kernels")]
    kernels: Vec<RawKernel>,
}

#[derive(Deserialize)]
struct RawKernel {
    #[serde(rename = ".name")]
    name: String,
    #[serde(rename = ".args", default)]
    args: Vec<Arg>,
    #[serde(rename = ".max_flat_workgroup_size")]
    max: usize,
    #[serde(rename = ".kernarg_segment_size")]
    segment: u32,
    #[serde(rename = ".group_segment_fixed_size")]
    fixed: u32,
}

#[derive(Deserialize)]
struct Arg {
    #[serde(rename = ".offset")]
    offset: u32,
    #[serde(rename = ".size")]
    size: u32,
    #[serde(rename = ".value_kind")]
    kind: String,
}

pub struct Kernel {
    pub name: String,
    pub signature: String,
    pub max: usize,
    pub fixed: u32,
}

impl RawKernel {
    fn checked(self) -> Result<Kernel> {
        ensure!(
            !self.name.is_empty()
                && self
                    .name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_'),
            "invalid kernel symbol"
        );
        ensure!(
            (1..=1024).contains(&self.max) && self.fixed <= 65536,
            "invalid kernel limits for {}",
            self.name
        );
        let mut end = 0;
        let mut signature = String::new();
        let mut hidden = false;
        for arg in self.args {
            ensure!(
                arg.size != 0 && arg.offset >= end,
                "overlapping argument in {}",
                self.name
            );
            end = arg
                .offset
                .checked_add(arg.size)
                .context("argument offset overflow")?;
            ensure!(
                end <= self.segment,
                "argument outside kernarg segment in {}",
                self.name
            );
            if arg.kind.starts_with("hidden_") {
                hidden = true;
                continue;
            }
            ensure!(
                !hidden && arg.offset.is_multiple_of(arg.size),
                "misaligned or out-of-order argument in {}",
                self.name
            );
            signature.push(match (arg.kind.as_str(), arg.size) {
                ("global_buffer", 8) => 'p',
                ("by_value", 4) => 'u',
                ("by_value", 8) => 'q',
                _ => bail!(
                    "unsupported {} of {} bytes in {}",
                    arg.kind,
                    arg.size,
                    self.name
                ),
            });
        }
        ensure!(signature.len() <= 16, "too many arguments in {}", self.name);
        Ok(Kernel {
            name: self.name,
            signature,
            max: self.max,
            fixed: self.fixed,
        })
    }
}

fn region(data: &[u8], offset: usize, len: usize) -> Result<&[u8]> {
    let end = offset.checked_add(len).context("ELF range overflow")?;
    data.get(offset..end).context("truncated ELF range")
}
fn u16_at(data: &[u8], at: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(region(data, at, 2)?.try_into()?) as usize)
}
fn u32_at(data: &[u8], at: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(region(data, at, 4)?.try_into()?) as usize)
}
fn u64_at(data: &[u8], at: usize) -> Result<usize> {
    Ok(usize::try_from(u64::from_le_bytes(
        region(data, at, 8)?.try_into()?,
    ))?)
}

pub fn parse(data: &[u8]) -> Result<Vec<Kernel>> {
    ensure!(
        data.starts_with(b"\x7fELF\x02\x01\x01") && u16_at(data, 18)? == 224,
        "expected AMDGPU ELF64"
    );
    let (table, stride, count) = (u64_at(data, 40)?, u16_at(data, 58)?, u16_at(data, 60)?);
    ensure!(stride >= 64 && count > 0, "missing ELF section table");
    let sections = region(data, table, stride * count)?;
    let mut metadata = None;
    for section in sections.chunks_exact(stride) {
        if u32_at(section, 4)? != 7 {
            continue;
        } // SHT_NOTE
        let mut notes = region(data, u64_at(section, 24)?, u64_at(section, 32)?)?;
        while !notes.is_empty() {
            let (owner, len, kind) = (u32_at(notes, 0)?, u32_at(notes, 4)?, u32_at(notes, 8)?);
            let name = region(notes, 12, owner)?;
            let pos = 12 + owner.next_multiple_of(4);
            let desc = region(notes, pos, len)?;
            if kind == 32 && name == b"AMDGPU\0" {
                ensure!(
                    metadata.replace(desc).is_none(),
                    "duplicate NT_AMDGPU_METADATA"
                );
            }
            notes = notes
                .get(pos + len.next_multiple_of(4)..)
                .context("truncated ELF note padding")?;
        }
    }
    let parsed: Metadata = rmp_serde::from_slice(metadata.context("missing NT_AMDGPU_METADATA")?)?;
    ensure!(!parsed.kernels.is_empty(), "empty AMDGPU kernel list");
    parsed.kernels.into_iter().map(RawKernel::checked).collect()
}

#[cfg(test)]
#[test]
fn offsets_and_segments_are_checked() {
    let kernel = |offset, segment| RawKernel {
        name: "test".into(),
        max: 64,
        segment,
        fixed: 0,
        args: vec![Arg {
            offset,
            size: 8,
            kind: "global_buffer".into(),
        }],
    };
    assert!(kernel(0, 8).checked().is_ok());
    assert!(kernel(4, 16).checked().is_err());
    assert!(kernel(0, 4).checked().is_err());
    assert!(kernel(u32::MAX - 3, u32::MAX).checked().is_err());
}
