//! The normal ordered digest owns the only file cursor. The startup
//! thread observes immutable copies with bounded backpressure and is
//! the only thread allowed to allocate or release device-visible storage.
use super::*;
use std::sync::mpsc::{Receiver, SyncSender, channel, sync_channel};
const BLOCK: usize = 1 << 20;
const DEPTH: usize = 256;
pub(super) const MAX_BYTES: u64 = ((DEPTH + 2) * BLOCK) as u64;

struct Tee<R> {
    input: R,
    ready: SyncSender<Vec<u8>>,
    spare: Receiver<Vec<u8>>,
}
impl<R: Read> Read for Tee<R> {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        let n = self.input.read(dst)?;
        for part in dst[..n].chunks(BLOCK) {
            let mut bytes = self.spare.try_recv().unwrap_or_default();
            bytes.clear();
            bytes
                .try_reserve_exact(part.len())
                .map_err(std::io::Error::other)?;
            bytes.extend_from_slice(part);
            self.ready
                .send(bytes)
                .map_err(|_| std::io::Error::other("verification observer stopped"))?;
        }
        Ok(n)
    }
}
fn observe<R: Read + Send>(
    reader: R,
    run: impl FnOnce(Tee<R>) -> Result<String> + Send,
    mut sink: impl FnMut(u64, &[u8]),
) -> Result<String> {
    std::thread::scope(|scope| {
        // Every copy is either in flight, recycling, or held by one
        // endpoint. The pool grows only on demand, up to DEPTH + 2 blocks.
        let (ready, pending) = sync_channel(DEPTH);
        let (recycle, spare) = channel();
        let tee = Tee {
            input: reader,
            ready,
            spare,
        };
        let worker = std::thread::Builder::new().spawn_scoped(scope, move || run(tee))?;
        let mut cursor = 0;
        for bytes in pending {
            sink(cursor, &bytes);
            cursor += bytes.len() as u64;
            let _ = recycle.send(bytes);
        }
        worker
            .join()
            .map_err(|_| anyhow::anyhow!("GGUF read worker panicked"))?
    })
}

pub(super) fn read(file: &File, sink: impl FnMut(u64, &[u8])) -> Result<String> {
    observe(file, |reader| digest(file, reader), sink)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observer_is_ordered_exact_and_rejects_truncation() -> Result<()> {
        let data: Vec<_> = (0..BLOCK * 3 + 113).map(|v| (v % 227) as u8).collect();
        let n = data.len() as u64;
        let expected = spud_format::sha256_stream(&mut &data[..], n)?;
        let mut seen = 0;
        let observed = observe(
            &data[..],
            |mut src| spud_format::sha256_stream(&mut src, n),
            |pos, bytes| {
                assert_eq!(pos, seen as u64);
                assert_eq!(bytes, &data[seen..seen + bytes.len()]);
                seen += bytes.len();
            },
        )?;
        assert_eq!(seen, data.len());
        assert_eq!(observed, expected);
        assert!(
            observe(
                &data[..],
                |mut src| spud_format::sha256_stream(&mut src, n + 1),
                |_, _| {}
            )
            .is_err()
        );
        Ok(())
    }
    #[test]
    fn dropped_consumer_releases_blocked_producer() {
        let result = std::panic::catch_unwind(|| {
            let data = vec![7u8; 4096];
            observe(
                &data[..],
                |mut src| {
                    let mut byte = [0];
                    for _ in 0..4096 {
                        src.read_exact(&mut byte)?;
                    }
                    Ok(String::new())
                },
                |_, _| panic!("observer stopped"),
            )
        });
        assert!(result.is_err());
    }
}
