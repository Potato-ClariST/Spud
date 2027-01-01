//! The reader fills one buffer while SHA-256 consumes the other.
//! Six 1 MiB buffers plus at most one page per buffer for alignment.
use super::*;
use std::sync::mpsc::{Receiver, Sender, channel};

use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug)]
pub(super) struct Cancelled;
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("peer verification failed")
    }
}
impl std::error::Error for Cancelled {}
fn check(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), Cancelled);
    Ok(())
}

const CHUNK: usize = PAGE * 256;

// Use the same address and transfer alignment as the direct PLE reader.
// The allocation stays in place as the Vec moves between queues.
fn aligned(bytes: &mut [u8]) -> &mut [u8] {
    let start = bytes.as_ptr().align_offset(PAGE);
    &mut bytes[start..start + CHUNK]
}
struct Chunk<'a> {
    bytes: Vec<u8>,
    len: usize,
    // Only the last chunk of a tensor supplies its complete digest.
    end: Option<(&'a str, &'a str)>,
}

struct Queue<'a> {
    free: Receiver<Vec<u8>>,
    ready: Sender<Chunk<'a>>,
}

impl<'a> Queue<'a> {
    fn take(&self) -> Result<Vec<u8>> {
        self.free.recv().context("digest reader stopped")
    }
    fn submit(&self, bytes: Vec<u8>, len: usize, end: Option<(&'a str, &'a str)>) -> Result<()> {
        self.ready
            .send(Chunk { bytes, len, end })
            .map_err(|_| anyhow::anyhow!("digest worker stopped"))
    }
}

fn pipeline<'a>(feed: impl FnOnce(&Queue<'a>) -> Result<()>) -> Result<()> {
    pipeline_digest(feed).map(drop)
}

/// A GGUF digest covers the full shard in file order, including gaps.
/// Reuse the v2 two-buffer pipeline with no per-tensor digest reset.
pub fn sha256_stream(input: &mut impl Read, mut len: u64) -> Result<String> {
    let hash = pipeline_digest(|q| {
        while len > 0 {
            let mut bytes = q.take()?;
            let n = len.min(CHUNK as u64) as usize;
            input.read_exact(&mut aligned(&mut bytes)[..n])?;
            q.submit(bytes, n, None)?;
            len -= n as u64;
        }
        Ok(())
    })?;
    Ok(hex::encode(hash.finalize()))
}

fn pipeline_digest<'a>(feed: impl FnOnce(&Queue<'a>) -> Result<()>) -> Result<Sha256> {
    std::thread::scope(|scope| {
        let (ready, work) = channel::<Chunk<'a>>();
        let (recycle, free) = channel();
        // Every submission requires ownership of one of these two buffers.
        for _ in 0..2 {
            recycle.send(vec![0u8; CHUNK + PAGE - 1])?;
        }
        let worker =
            std::thread::Builder::new().spawn_scoped(scope, move || -> Result<Sha256> {
                let mut digest = Sha256::new();
                for mut chunk in work {
                    digest.update(&aligned(&mut chunk.bytes)[..chunk.len]);
                    if let Some((name, expected)) = chunk.end {
                        ensure!(
                            hex::encode(digest.finalize_reset()) == expected,
                            "checksum mismatch for {name}"
                        );
                    }
                    // The producer drops the receiver after the final submit.
                    let _ = recycle.send(chunk.bytes);
                }
                Ok(digest)
            })?;
        let q = Queue { free, ready };
        let result = feed(&q);
        drop(q);
        // Prefer a checksum failure over the resulting closed channel.
        let hash = worker
            .join()
            .map_err(|_| anyhow::anyhow!("digest worker panicked"))??;
        result.map(|_| hash)
    })
}

pub(super) fn main_file(
    pack: &mut (impl Read + Seek),
    tensors: &[Tensor],
    cancel: &AtomicBool,
) -> Result<()> {
    pack.seek(SeekFrom::Start(64))?;
    pipeline(|hash| {
        for t in tensors.iter().filter(|t| t.role != Role::Ple) {
            check(cancel)?;
            padding(pack, t.offset)?;
            let mut left = t.encoding.bytes(&t.dims)?;
            ensure!(
                matches!(t.layout, Layout::DenseLe | Layout::BlockLe)
                    && left == t.stored_bytes
                    && left > 0,
                "invalid main tensor layout"
            );
            while left > 0 {
                check(cancel)?;
                let mut bytes = hash.take()?;
                let n = left.min(CHUNK as u64) as usize;
                pack.read_exact(&mut aligned(&mut bytes)[..n])?;
                left -= n as u64;
                hash.submit(bytes, n, (left == 0).then_some((&t.name, &t.sha256)))?;
            }
        }
        let end = crate::page(pack.stream_position()?)?;
        padding(pack, end)
    })
}

pub(super) fn sidecar(
    ple: &mut (impl Read + Seek),
    required: RequiredFile<'_>,
    expected: &str,
    cancel: &AtomicBool,
) -> Result<()> {
    required.check_length(ple.seek(SeekFrom::End(0))?)?;
    ple.rewind()?;
    let t = required.tensor;
    let mut left = t.encoding.bytes(&t.dims)?;
    ensure!(
        t.dims.len() == 2 && t.dims[1] > 0 && left.is_multiple_of(t.dims[1]),
        "invalid PLE dimensions"
    );
    let row = usize::try_from(left / t.dims[1])?;
    ensure!((1..=PAGE).contains(&row), "invalid PLE row");
    let unit = (PAGE / row) * row;
    ensure!(
        left > 0 && left.div_ceil(unit as u64).checked_mul(PAGE as u64) == Some(t.stored_bytes),
        "invalid PLE page count"
    );
    pipeline(|logical| {
        pipeline(|physical| {
            while left > 0 {
                check(cancel)?;
                let mut pages = physical.take()?;
                let mut rows = logical.take()?;
                let n = left.min((unit * (CHUNK / PAGE)) as u64) as usize;
                let len = n.div_ceil(unit) * PAGE;
                let raw = &mut aligned(&mut pages)[..len];
                ple.read_exact(raw)?;
                for (dst, page) in aligned(&mut rows)[..n]
                    .chunks_mut(unit)
                    .zip(raw.as_chunks::<PAGE>().0)
                {
                    dst.copy_from_slice(&page[..dst.len()]);
                    ensure!(
                        page[dst.len()..].iter().all(|&b| b == 0),
                        "nonzero PLE padding"
                    );
                }
                left -= n as u64;
                physical.submit(
                    pages,
                    len,
                    (left == 0).then_some((required.extension, expected)),
                )?;
                logical.submit(rows, n, (left == 0).then_some((&t.name, &t.sha256)))?;
            }
            Ok(())
        })
    })
}
