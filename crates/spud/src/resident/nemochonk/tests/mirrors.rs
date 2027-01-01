//! Check exact byte placement independently of the arithmetic tests.
//! Cycle all formats through both directions, including non-page strides.
use super::*;
use crate::resident::operators::tests::formats::FORMATS;
use spud_format::{Inventory, Tensor, graph::Role, layout::Layout};
use spud_reference::WeightReader;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::sync::Arc;

struct Image(Arc<[u8]>);
struct Reader(Cursor<Arc<[u8]>>);
impl Read for Reader {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        self.0.read(dst)
    }
}
impl Seek for Reader {
    fn seek(&mut self, at: SeekFrom) -> std::io::Result<u64> {
        self.0.seek(at)
    }
}
impl WeightReader for Reader {}
impl WeightSource for Image {
    fn reader(&self) -> Result<Box<dyn WeightReader>> {
        Ok(Box::new(Reader(Cursor::new(self.0.clone()))))
    }
    fn spec(&self) -> &ModelSpec {
        unreachable!("byte loader should be model independent")
    }
    fn inventory(&self) -> &Inventory {
        unreachable!("already resolved by the planner")
    }
}

#[test]
#[ignore = "requires native gfx1201"]
fn device_mirrored_expert_formats() -> Result<()> {
    mirrors(false)?;
    mirrors(true)
}

fn mirrors(stage: bool) -> Result<()> {
    const N: usize = 7;
    const V: usize = 3;
    let mut gpu = Gpu::open_dense()?;
    // Deliberately force flushes between experts.
    let list = gpu.alloc(80)?;
    let mut loader = startup::Preload::new(Some(list));
    let capacity = V * 256 * 256 * 4 + 32;
    let buffers = [gpu.alloc(capacity)?, gpu.alloc(capacity)?];
    let guard = vec![0xa5u8; capacity];
    for (i, up) in FORMATS.into_iter().enumerate() {
        let down = FORMATS[(i + 1) % FORMATS.len()];
        let mut payload = vec![0x17; 32];
        let mut tensors = Vec::new();
        let mut dst = vec![];
        let mut strides = vec![];
        for (j, encoding) in [up, down].into_iter().enumerate() {
            let dims = vec![256, if j == 0 { 128 } else { 256 }, N as u64];
            let stored_bytes = encoding.bytes(&dims)?;
            let stride = stored_bytes as usize / N;
            tensors.push(Tensor {
                name: format!("projection-{j}"),
                role: Role::Expert,
                source: 0,
                encoding,
                layout: Layout::BlockLe,
                dims,
                offset: payload.len() as u64,
                stored_bytes,
                sha256: String::new(),
            });
            payload
                .extend((0..stored_bytes as usize).map(|k| (k * 19 + k / stride + 71 * j) as u8));
            buffers[j].upload(&guard)?;
            dst.push(buffers[j].part(16, V * stride));
            strides.push(stride);
        }
        let source = Image(payload.into());
        let order = loader.order(&[15, 0, 1, 27, 2, 23, 4], V, V * (strides[0] + strides[1]))?;
        let copy = |t: &Tensor| -> Result<_> {
            let mut writer = crate::resident::gpu::StagedWrite::new(t.stored_bytes as usize)?;
            let bytes = &source.0[t.offset as usize..][..t.stored_bytes as usize];
            for (n, row) in bytes.chunks(131_071).enumerate() {
                writer.extend(n * 131_071, row)?;
            }
            writer.finish()
        };
        let ready = if stage {
            Some((copy(&tensors[0])?, copy(&tensors[1])?))
        } else {
            None
        };
        // The staging branch must never fall back to a second file read.
        let empty = Image(Arc::from([]));
        let input = if stage { &empty } else { &source };
        let (a, b) =
            loader.mirrored(input, [&tensors[0], &tensors[1]], &dst, &order, &gpu, ready)?;
        let owners = [a, b];
        let mut tables = [vec![], vec![]];
        let mut mapped = [vec![], vec![]];
        for j in 0..2 {
            let t = &tensors[j];
            let stride = strides[j];
            let original = &source.0[t.offset as usize..][..stride * N];
            ensure!(original == &*owners[j]);
            let src = owners[j].device().unwrap();
            let mut result = vec![0u8; capacity];
            buffers[j].read(&mut result)?;
            ensure!(
                result[..16] == guard[..16]
                    && result[16 + V * stride..] == guard[16 + V * stride..]
            );
            for (id, &slot) in order.slots.iter().enumerate() {
                let slot = slot as usize;
                if slot < V {
                    ensure!(
                        result[16 + slot * stride..][..stride] == original[id * stride..][..stride]
                    );
                }
                let host = u64::from(src.part(id * stride, stride));
                mapped[j].push(host);
                tables[j].push(if id < V {
                    dst[j].part(id * stride, stride).into()
                } else {
                    host
                });
            }
        }
        let [mut u, mut d] = tables;
        let mut cache = moe_nc::Cache::new(&u, &d, V, V).unwrap();
        cache.backing(&owners, V, strides[0], strides[1])?;
        cache.install_order(&order.slots, &mut u, &mut d)?;
        for (j, table) in [u, d].iter().enumerate() {
            for (id, &slot) in order.slots.iter().enumerate() {
                let slot = slot as usize;
                let want = if slot < V {
                    dst[j].part(slot * strides[j], strides[j]).into()
                } else {
                    mapped[j][id]
                };
                ensure!(table[id] == want);
            }
        }
        eprintln!("MIRROR {up:?} {down:?} {} {}", strides[0], strides[1]);
        if i == 0 {
            let short = Image(source.0[..source.0.len() - 1].into());
            ensure!(
                loader
                    .mirrored(&short, [&tensors[0], &tensors[1]], &dst, &order, &gpu, None)
                    .is_err()
            );
        }
    }
    Ok(())
}
