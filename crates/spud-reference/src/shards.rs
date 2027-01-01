//! A logical address is a shard's base plus a physical byte offset. Bases
//! follow split.no, never pack page alignment. Gaps are not readable.
use crate::WeightReader;
use anyhow::{Context, Result, ensure};
use spud_format::Tensor;
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    sync::Arc,
};

#[derive(Debug)]
struct Extent {
    start: u64,
    end: u64,
    file: usize,
    physical: u64,
}
pub struct Shards {
    files: Vec<File>,
    ranges: Vec<Extent>,
    len: u64,
}
impl Shards {
    pub(crate) fn new(files: Vec<File>, tensors: &mut [Tensor]) -> Result<Self> {
        let mut bases = Vec::new();
        let mut len = 0u64;
        for f in &files {
            let n = f.metadata()?.len();
            bases.push((len, n));
            len = len.checked_add(n).context("shard address overflow")?;
        }
        ensure!(!files.is_empty(), "no shards");
        let mut ranges = Vec::new();
        for t in tensors {
            let &(base, size) = bases.get(t.source).context("missing tensor shard")?;
            let physical = t.offset;
            ensure!(
                t.stored_bytes != 0
                    && physical
                        .checked_add(t.stored_bytes)
                        .is_some_and(|end| end <= size),
                "{} outside shard",
                t.name
            );
            t.offset += base;
            ranges.push(Extent {
                start: t.offset,
                end: t.offset + t.stored_bytes,
                file: t.source,
                physical,
            });
        }
        ranges.sort_unstable_by_key(|r| r.start);
        ensure!(
            ranges.windows(2).all(|w| w[0].end <= w[1].start),
            "overlapping logical weights"
        );
        Ok(Self { files, ranges, len })
    }

    pub(crate) fn append(&mut self, file: File, tensors: &mut [Tensor]) -> Result<()> {
        let end = self
            .len
            .checked_add(file.metadata()?.len())
            .context("shard overflow")?;
        let mut cursor = self.len;
        for t in tensors {
            let physical = t.offset;
            t.offset = self.len.checked_add(physical).context("offset overflow")?;
            ensure!(t.offset >= cursor, "overlapping companion tensors");
            cursor = t
                .offset
                .checked_add(t.stored_bytes)
                .context("length overflow")?;
            ensure!(cursor <= end, "truncated companion tensor");
            self.ranges.push(Extent {
                start: t.offset,
                end: cursor,
                file: self.files.len(),
                physical,
            });
        }
        self.files.push(file);
        self.len = end;
        Ok(())
    }
    pub(crate) fn files(&self) -> &[File] {
        &self.files
    }
    pub(crate) fn len(&self) -> u64 {
        self.len
    }
    fn extent(&self, offset: u64) -> io::Result<&Extent> {
        self.ranges
            .get(self.ranges.partition_point(|r| r.end <= offset))
            .filter(|r| r.start <= offset)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "not a tensor address"))
    }
    fn locate(&self, offset: u64, bytes: u64) -> io::Result<(&File, u64)> {
        let r = self.extent(offset)?;
        if bytes > r.end - offset {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read crosses tensor bounds",
            ));
        }
        Ok((&self.files[r.file], r.physical + (offset - r.start)))
    }
    pub(crate) fn read_range(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        let (file, pos) = self.locate(offset, out.len() as u64)?;
        read_exact_at(file, pos, out)?;
        Ok(())
    }
    pub(crate) fn reader(self: &Arc<Self>) -> Box<dyn WeightReader> {
        Box::new(Cursor {
            source: self.clone(),
            pos: 0,
        })
    }
}

fn read_at(file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_read(dst, offset)
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_at(dst, offset)
    }
}
pub(crate) fn read_exact_at(file: &File, mut pos: u64, mut out: &mut [u8]) -> io::Result<()> {
    while !out.is_empty() {
        let n = read_at(file, pos, out)?;
        if n == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        pos += n as u64;
        out = &mut out[n..];
    }
    Ok(())
}

struct Cursor {
    source: Arc<Shards>,
    pos: u64,
}
impl Seek for Cursor {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.pos = match from {
            SeekFrom::Start(offset) => Some(offset),
            SeekFrom::Current(delta) => self.pos.checked_add_signed(delta),
            SeekFrom::End(delta) => self.source.len.checked_add_signed(delta),
        }
        .filter(|p| *p <= self.source.len)
        .ok_or(io::ErrorKind::InvalidInput)?;
        Ok(self.pos)
    }
}
impl Read for Cursor {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() || self.pos == self.source.len {
            return Ok(0);
        }
        let (file, pos) = self.source.locate(self.pos, dst.len() as u64)?;
        let n = read_at(file, pos, dst)?;
        self.pos += n as u64;
        Ok(n)
    }
}
impl WeightReader for Cursor {
    fn direct_range(&self, offset: u64, len: u64) -> io::Result<Option<(&File, u64)>> {
        self.source.locate(offset, len).map(Some)
    }
}

#[cfg(test)]
mod tests;
