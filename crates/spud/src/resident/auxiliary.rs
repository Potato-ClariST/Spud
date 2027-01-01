//! Checked, immutable GGUF weights shared by optional adapters.
use super::{Gpu, Span};
use crate::ops::{Matrix, linear};
use anyhow::{Context, Result, ensure};
use spud_format::layout::Encoding;
use spud_reference::{gguf, open_read};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub(super) struct Weights {
    pub(super) file: File,
    pub meta: gguf::Metadata,
    pub entries: HashMap<String, gguf::Entry>,
}
impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let file = open_read(path)?;
        let d = gguf::read(
            std::io::BufReader::new(&file),
            file.metadata()?.len(),
            |_| Ok(()),
        )?;
        let mut entries = HashMap::new();
        for e in d.entries {
            ensure!(
                entries.insert(e.name.clone(), e).is_none(),
                "duplicate GGUF weight"
            );
        }
        Ok(Self {
            file,
            meta: d.meta,
            entries,
        })
    }
    pub fn check(&self, name: &str, shape: &[usize], formats: &[Encoding]) -> Result<&gguf::Entry> {
        let e = self
            .entries
            .get(name)
            .with_context(|| format!("missing auxiliary tensor {name}"))?;
        ensure!(
            e.dims.iter().copied().eq(shape.iter().map(|&n| n as u64))
                && formats.contains(&e.encoding),
            "incompatible auxiliary tensor {name}: {:?} {:?}",
            e.dims,
            e.encoding
        );
        Ok(e)
    }
    pub fn load(&self, name: &str, dst: Span, buf: &mut [u8]) -> Result<Span> {
        let e = self.entries.get(name).context("missing auxiliary tensor")?;
        let len = usize::try_from(e.bytes)?;
        ensure!(
            len <= dst.size() && !buf.is_empty(),
            "short auxiliary staging buffer"
        );
        let mut file = &self.file;
        file.seek(SeekFrom::Start(e.offset))?;
        for pos in (0..len).step_by(buf.len()) {
            let n = buf.len().min(len - pos);
            file.read_exact(&mut buf[..n])?;
            dst.part(pos, n).upload(&buf[..n])?;
        }
        Ok(dst.part(0, len))
    }
}
pub(super) fn project(g: &Gpu, m: Matrix, x: Span, pack: Span, out: Span, n: usize) -> Result<()> {
    linear::project(g, m, linear::pack(g, m, x, pack, n)?, out, n)
}
