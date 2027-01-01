//! A checked logical weight address space. A sharded source may implement
//! seek/read across files. It need not materialize a contiguous converted pack.
use crate::{Shards, Weights};
use anyhow::{Context, Result};
use spud_format::{Inventory, ModelSpec, Tensor, graph::Role, layout::Encoding};
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    sync::Arc,
};

pub trait WeightReader: Read + Seek + Send {
    /// Return a synchronous handle and exact physical start for the entire
    /// requested range. The caller must use positioned I/O.
    fn direct_range(&self, _offset: u64, _len: u64) -> io::Result<Option<(&File, u64)>> {
        Ok(None)
    }
}
impl WeightReader for File {
    fn direct_range(&self, offset: u64, len: u64) -> io::Result<Option<(&File, u64)>> {
        let size = self.metadata()?.len();
        if offset.checked_add(len).is_none_or(|n| n > size) {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(Some((self, offset)))
    }
}
pub trait WeightSource: Sync {
    fn inventory(&self) -> &Inventory;
    fn spec(&self) -> &ModelSpec;
    fn reader(&self) -> Result<Box<dyn WeightReader>>;
    fn main_bytes(&self) -> Result<u64> {
        Ok(self.reader()?.seek(SeekFrom::End(0))?)
    }
    fn storage(&self) -> Result<Option<(File, Option<File>)>> {
        Ok(None)
    }
    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.inventory()
            .tensors
            .iter()
            .find(|t| t.name == name)
            .with_context(|| format!("missing {name}"))
    }
    fn read_range(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        let mut reader = self.reader()?;
        reader.seek(SeekFrom::Start(offset))?;
        reader.read_exact(out)?;
        Ok(())
    }
    fn ple_hash(&self) -> Result<&spud_format::graph::PleHash> {
        self.inventory()
            .ple
            .as_ref()
            .context("model has no PLE hash")
    }
    fn ple_encoding(&self) -> Option<Encoding> {
        self.inventory()
            .tensors
            .iter()
            .find(|t| t.role == Role::Ple)
            .map(|t| t.encoding)
    }
}
pub enum Main {
    V2(File),
    Gguf(Arc<Shards>),
}

/// The same inventory drives the concrete v2, GGUF and auto-detected models.
pub trait Backing: Sync {
    fn storage_file(&self) -> &File;
    fn main_reader(&self) -> Result<Box<dyn WeightReader>>;
    fn length(&self) -> Result<u64>;
    fn read_at(&self, pos: u64, out: &mut [u8]) -> Result<()>;
}
impl Backing for File {
    fn storage_file(&self) -> &File {
        self
    }
    fn main_reader(&self) -> Result<Box<dyn WeightReader>> {
        Ok(Box::new(self.try_clone()?))
    }
    fn length(&self) -> Result<u64> {
        Ok(self.metadata()?.len())
    }
    fn read_at(&self, pos: u64, out: &mut [u8]) -> Result<()> {
        Ok(crate::shards::read_exact_at(self, pos, out)?)
    }
}
impl Backing for Arc<Shards> {
    fn storage_file(&self) -> &File {
        &self.files()[0]
    }
    fn main_reader(&self) -> Result<Box<dyn WeightReader>> {
        Ok(self.reader())
    }
    fn length(&self) -> Result<u64> {
        Ok(self.len())
    }
    fn read_at(&self, pos: u64, out: &mut [u8]) -> Result<()> {
        self.read_range(pos, out)
    }
}
impl Main {
    fn backing(&self) -> &dyn Backing {
        match self {
            Self::V2(f) => f,
            Self::Gguf(s) => s,
        }
    }
}
impl Backing for Main {
    fn storage_file(&self) -> &File {
        self.backing().storage_file()
    }
    fn main_reader(&self) -> Result<Box<dyn WeightReader>> {
        self.backing().main_reader()
    }
    fn length(&self) -> Result<u64> {
        self.backing().length()
    }
    fn read_at(&self, pos: u64, out: &mut [u8]) -> Result<()> {
        self.backing().read_at(pos, out)
    }
}

impl<S: Backing> WeightSource for Weights<S> {
    fn main_bytes(&self) -> Result<u64> {
        self.main.length()
    }
    fn storage(&self) -> Result<Option<(File, Option<File>)>> {
        if self.inventory.sources.is_empty() {
            return Ok(None);
        }
        Ok(Some((
            self.main.storage_file().try_clone()?,
            self.side.as_ref().map(File::try_clone).transpose()?,
        )))
    }
    fn inventory(&self) -> &Inventory {
        &self.inventory
    }
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn reader(&self) -> Result<Box<dyn WeightReader>> {
        anyhow::ensure!(!self.inventory.sources.is_empty(), "directory only");
        self.main.main_reader()
    }
    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensor(name)
    }
    fn read_range(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        anyhow::ensure!(!self.inventory.sources.is_empty(), "directory only");
        self.main.read_at(offset, out)
    }
}
