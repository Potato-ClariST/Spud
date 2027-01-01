//! On-demand transport of selected *RAM* experts. The device consumes the
//! same descriptor tables and quantized kernels as an elastic expert loan.
use super::{Gpu, Layer, Span, gpu::WeightUploads, weights::quant::DeviceExperts};
use anyhow::{Result, ensure};
use std::cell::{Cell, RefCell};
const WIDTH: usize = 256;
const TABLE: usize = 3 * WIDTH * 8;
pub(super) struct Ring {
    device: Span,
    uploads: RefCell<WeightUploads>,
    pub bytes: Cell<u64>,
}
fn row_count(bytes: usize) -> Result<usize> {
    ensure!(
        bytes.is_multiple_of(64) && (64..=8 * 64).contains(&bytes),
        "invalid spill route extent"
    );
    Ok(bytes / 64)
}
fn needs_upload(ids: &[u32], first_pageable: usize) -> Result<bool> {
    let mut needed = false;
    for row in ids.as_chunks::<16>().0 {
        for &id in &row[..8] {
            ensure!((id as usize) < WIDTH, "invalid expert slot");
            needed |= id as usize >= first_pageable;
        }
    }
    Ok(needed)
}
impl Ring {
    pub fn new(gpu: &mut Gpu, bytes: usize) -> Result<Self> {
        ensure!(bytes >= TABLE);
        Ok(Self {
            device: gpu.alloc(bytes)?,
            uploads: RefCell::new(WeightUploads::new()?),
            bytes: Cell::default(),
        })
    }
    pub fn stage(
        &self,
        layer: &Layer,
        mut w: DeviceExperts,
        routes: Span,
    ) -> Result<DeviceExperts> {
        ensure!(
            w.tables.is_none() && w.window_cache.is_none(),
            "spill cannot alias elastic tables"
        );
        let n = row_count(routes.size())?;
        let strides = w.layout.strides();
        // All three matrices have the same split, checked by prepare_decode.
        if w.first == WIDTH {
            return Ok(w);
        }
        let first_pageable = w.first + w.mapped[0].size() / strides[0];
        ensure!(first_pageable <= WIDTH);
        if first_pageable == WIDTH {
            return Ok(w);
        }
        // This read also fences the previous consumer before reusing the
        // fixed-size staging slab. Route IDs are already physical slots.
        let mut ids = [0u32; 8 * 16];
        routes.read(&mut ids[..n * 16])?;
        if !needs_upload(&ids[..n * 16], first_pageable)? {
            return Ok(w);
        }
        let matrices = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .map(|key| &layer.host[key]);
        let mut pointers = [[0u64; WIDTH]; 3];
        let mut offset = TABLE;
        let mut uploads = self.uploads.borrow_mut();
        for row in ids[..16 * n].as_chunks::<16>().0 {
            for &id in &row[..8] {
                let slot = id as usize;
                ensure!(slot < WIDTH);
                if pointers[0][slot] != 0 {
                    continue;
                }
                for (i, &stride) in strides.iter().enumerate() {
                    let src = if slot < w.first {
                        w.vram[i].part(slot * stride, stride)
                    } else {
                        let pos = (slot - w.first) * stride;
                        if pos + stride <= w.mapped[i].size() {
                            w.mapped[i].part(pos, stride)
                        } else {
                            ensure!(
                                offset + stride <= self.device.size(),
                                "spill staging overflow"
                            );
                            let mut bytes = matrices[i].range(pos, stride)?;
                            let dst = self.device.part(offset, stride);
                            uploads.append(&mut bytes, dst, 0, stride)?;
                            offset += stride;
                            dst
                        }
                    };
                    pointers[i][slot] = src.into();
                }
            }
        }
        self.bytes
            .set(self.bytes.get().saturating_add((offset - TABLE) as u64));
        self.device.part(0, TABLE).upload(pointers.as_flattened())?;
        w.tables = Some(std::array::from_fn(|i| {
            self.device.part(i * WIDTH * 8, WIDTH * 8)
        }));
        Ok(w)
    }
}

#[cfg(test)]
mod tests;
