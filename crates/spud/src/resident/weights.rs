use super::{
    cpu,
    gpu::{Gpu, Span},
};
use crate::plan::Placement;
use anyhow::{Context, Result, bail, ensure};
use spud_format::{
    Tensor,
    graph::Role,
    layout::Encoding::{self, *},
};
#[cfg(all(test, feature = "replay"))]
use spud_reference::Model;
use std::{
    collections::HashMap,
    ffi::CStr,
    io::{Seek, SeekFrom},
};

#[cfg(test)]
use std::io::Read;

// Shape-specific kernels and the generic reader consume the same v2 blocks.
fn block_kernel(enc: Encoding, cols: usize, rows: usize) -> Option<&'static CStr> {
    match (enc, cols, rows) {
        (Q5_K, 2048, 12288) => Some(c"project_q5"),
        (Q5_K, 8192, 260) => Some(c"project_q5_hc"),
        (Q6_K, 2048, 248320) => Some(c"project_q6"),
        (Q8_0, 4096, 2048) => Some(c"project_q8_4096"),
        (Q8_0, 2048, 8192) => Some(c"project_q8_2048"),
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum BlockKernel {
    Dense(&'static CStr),
    Routed(&'static CStr),
    // Mixed XL experts are consumed by the native GGML kernels.
    ExpertQuant,
    Quant,
    // Independent MMVQ rows for short draft replays.
    DraftRows,
    // An FP32 plane whose weights are all BF16 values.
    Halves,
}

fn routed_kernel(enc: Encoding, cols: usize, rows: usize) -> Option<BlockKernel> {
    match (enc, cols, rows) {
        (IQ4_XS, 2048, 512) => Some(BlockKernel::Routed(c"routed_iq4")),
        (Q4_K, 512, 2048) => Some(BlockKernel::Routed(c"routed_q4")),
        (Q5_K, 2048, 512) => Some(BlockKernel::Routed(c"routed_q5_gu")),
        (Q5_K, 512, 2048) => Some(BlockKernel::Routed(c"routed_q5_down")),
        (_, 2048, 512) | (_, 512, 2048) => Some(BlockKernel::ExpertQuant),
        _ => None,
    }
}

pub(super) mod quant;

pub struct Matrix {
    label: String,
    data: Span,
    enc: Encoding,
    kind: u32,
    blocks: Option<BlockKernel>,
    cols: usize,
    rows: usize,
    stride: usize,
}
impl Matrix {
    fn view(t: &Tensor, name: &str, kind: u32, data: Span, rdna4: bool) -> Self {
        let stride = t.stored_bytes as usize / t.dims.get(2).copied().unwrap_or(1) as usize;
        let cols = t.dims[0] as usize;
        let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
        let accelerated = rdna4
            && t.role != Role::Expert
            && t.dims.len() == 2
            && name != "token_embd.weight"
            && !quant::plain(t.encoding)
            && if quant::native_low_bits(t.encoding) {
                // Native MMVQ, window and prompt dots guard the last row.
                // Even a single block of 64 or 128 inputs is a valid row.
                t.encoding
                    .bytes(&t.dims)
                    .is_ok_and(|bytes| bytes == stride as u64)
            } else {
                cols.is_multiple_of(256)
                    && rows.is_multiple_of(4)
                    // Keep FP32 K-quant kernels for the 260-row matrices.
                    && (!matches!(t.encoding, Q4_K | Q5_K | Q6_K | Q8_K) || rows.is_multiple_of(64))
                    && stride.is_multiple_of(32 * t.encoding.block().1)
            };
        Matrix {
            label: format!(
                "project.{}.{:?}",
                name.trim_end_matches(".weight"),
                t.encoding
            ),
            data,
            enc: t.encoding,
            kind,
            blocks: if accelerated && t.role == Role::Mtp && name != "nextn.eh_proj.weight" {
                Some(BlockKernel::DraftRows)
            } else if accelerated {
                Some(BlockKernel::Quant)
            } else if t.dims.len() == 3 {
                routed_kernel(t.encoding, cols, rows)
            } else if t.dims.len() == 2 && name != "token_embd.weight" {
                block_kernel(t.encoding, cols, rows).map(BlockKernel::Dense)
            } else {
                None
            },
            cols,
            rows,
            stride,
        }
    }

    fn routed(&self, gpu: &Gpu, x: Span, y: Span, ids: &[usize]) -> Result<()> {
        ensure!((1..=8).contains(&ids.len()), "invalid route count");
        let down = match (self.cols, self.rows) {
            (512, 2048) => true,
            (2048, 512) => false,
            _ => bail!("invalid expert shape"),
        };
        let inputs = if down { ids.len() } else { 1 };
        ensure!(x.size() >= inputs * self.cols * 4 && y.size() >= ids.len() * self.rows * 4);
        let mut routes = [0u8; 8];
        for (slot, &id) in routes.iter_mut().zip(ids) {
            ensure!(id < self.data.size() / self.stride, "nonresident expert");
            *slot = u8::try_from(id)?;
        }
        let kernel = match self.blocks {
            Some(BlockKernel::Routed(kernel)) => kernel,
            Some(
                BlockKernel::Dense(_)
                | BlockKernel::Quant
                | BlockKernel::ExpertQuant
                | BlockKernel::DraftRows
                | BlockKernel::Halves,
            ) => {
                bail!("dense kernel used for experts")
            }
            None => {
                // Preserve the plane reader for other supported encoding/shape pairs.
                for (p, &id) in ids.iter().enumerate() {
                    let a = if down {
                        x.floats(p * self.cols, self.cols)
                    } else {
                        x
                    };
                    self.project(gpu, a, y.floats(p * self.rows, self.rows), id)?;
                }
                return Ok(());
            }
        };
        gpu.launch(
            kernel,
            ids.len() * self.rows / 4,
            128,
            &mut [
                self.data.into(),
                x.into(),
                y.into(),
                crate::resident::gpu::Argument::U64(u64::from_le_bytes(routes)),
            ],
        )
    }

    fn validate_upload(&self) -> Result<()> {
        if self.blocks.is_some() {
            ensure!(
                self.stride == self.enc.bytes(&[self.cols as u64, self.rows as u64])? as usize,
                "invalid contiguous projection size"
            );
        }
        Ok(())
    }
    #[cfg(test)]
    fn upload(&self, file: &mut impl Read, staging: &mut [u8]) -> Result<()> {
        self.validate_upload()?;
        ensure!(!staging.is_empty(), "insufficient weight staging");
        // The v2 file and device have identical bytes. Reads may split a
        // block as long as the full upload finishes before the first user.
        for offset in (0..self.data.size()).step_by(staging.len()) {
            let n = staging.len().min(self.data.size() - offset);
            file.read_exact(&mut staging[..n])?;
            self.data.part(offset, n).upload(&staging[..n])?;
        }
        Ok(())
    }

    /// The FP32 readers of gemv.hip decode the first ten encodings only.
    fn plane(&self) -> Result<()> {
        ensure!(
            self.kind < 10,
            "{}: no FP32 projection for {:?}",
            self.label,
            self.enc
        );
        Ok(())
    }

    pub fn project(&self, gpu: &Gpu, x: Span, y: Span, expert: usize) -> Result<()> {
        let (n, b) = self.enc.block();
        let offset = expert
            .checked_mul(self.stride)
            .context("expert offset overflow")?;
        let data = self.data.part(offset, self.stride);
        assert!(x.size() >= 4 * self.cols && y.size() >= 4 * self.rows);
        if matches!(
            self.blocks,
            Some(BlockKernel::Quant | BlockKernel::DraftRows)
        ) {
            return self.quant_dense(gpu, x, y, 1, self.cols);
        }
        if let Some(BlockKernel::Routed(_) | BlockKernel::ExpertQuant) = self.blocks {
            bail!("routed kernel requires route IDs");
        }
        if let Some(BlockKernel::Dense(kernel)) = self.blocks {
            return gpu.launch_named(
                kernel,
                &self.label,
                self.rows / 4,
                128,
                &mut [data.into(), x.into(), y.into()],
            );
        }
        self.plane()?;
        gpu.launch_named(
            c"project",
            &self.label,
            self.rows.div_ceil(4),
            128,
            &mut [
                data.into(),
                x.into(),
                y.into(),
                u32::try_from(self.rows)?.into(),
                u32::try_from(self.cols)?.into(),
                self.kind.into(),
                u32::try_from(n)?.into(),
                u32::try_from(b)?.into(),
            ],
        )
    }
}

#[derive(Default)]
pub struct Layer {
    device: HashMap<String, Matrix>,
    pub host: HashMap<String, cpu::Matrix>,
    pub slots: Option<Vec<spud_format::ExpertId>>,
    // Only the unrouted fallback replays a swap history. Routed workers
    // restore arbitrary cycles from the fixed-size logical map.
    swaps: Vec<Vec<(usize, usize)>>,
    pub decode: Option<quant::DeviceExperts>,
}

mod placement;
#[cfg(test)]
use placement::promotions;

impl Layer {
    // Use native draft blocks and the same
    // FP32 reduction order as the plane reader. All experts fit on device.
    pub fn load_mtp(pack: &dyn spud_reference::WeightSource, slab: Span) -> Result<Self> {
        let mut file = pack.reader()?;
        let mut staging = super::gpu::WeightUploads::new()?;
        let mut layer = Self::default();
        check_mtp(pack)?;
        let mut offset = 0;
        for t in pack
            .inventory()
            .tensors
            .iter()
            .filter(|t| t.role == Role::Mtp)
        {
            let name = t
                .name
                .strip_prefix("blk.40.")
                .context("unexpected MTP block")?
                .replace("nextn.hc_head_", "output_hc_");
            let data = slab.part(offset, t.stored_bytes as usize);
            let mut matrix = Matrix::view(t, &name, kind(t)?, data, true);
            file.seek(SeekFrom::Start(t.offset))?;
            matrix.validate_upload()?;
            if matrix.router(&name) {
                let mut input = load::LowHalves::new(&mut file);
                staging.append(&mut input, slab, offset, data.size())?;
                matrix.mark_halves(input.zero());
            } else {
                staging.append(&mut file, slab, offset, data.size())?;
            }
            layer.device.insert(name, matrix);
            offset += data.size();
        }
        staging.finish()?;
        ensure!(
            offset == slab.size()
                && layer.f32_router().is_some()
                && layer.get("ffn_gate_inp_shexp.weight").size() == 2048 * 4
        );
        for (name, k, rows) in [
            ("ffn_gate_exps.weight", 2048, 512),
            ("ffn_up_exps.weight", 2048, 512),
            ("ffn_down_exps.weight", 512, 2048),
        ] {
            let m = &layer.device[name];
            ensure!(
                (m.cols, m.rows) == (k, rows)
                    && matches!(
                        m.blocks,
                        Some(BlockKernel::Routed(_) | BlockKernel::ExpertQuant)
                    )
                    && m.data.size() == 256 * quant::expert_bytes(m.enc),
                "invalid draft experts"
            );
        }
        Ok(layer)
    }

    pub fn encoding(&self, name: &str) -> Encoding {
        self.device[name].enc
    }

    pub fn get(&self, name: &str) -> Span {
        self.device[name].data
    }
    pub fn mv(&self, gpu: &Gpu, name: &str, x: Span, y: Span) -> Result<()> {
        self.device[name].project(gpu, x, y, 0)
    }
    /// `norm` of the four 2,048-value streams of each token into `norm`,
    /// then `mm` of the normalized rows. With `inject` as `(code, values)`,
    /// first add the values to the streams as `hc::inject` does. Returns true
    /// when the fused prompt path stored each stream row's RMS scale in `norm`
    /// instead of the normalized rows (see `hc::Normed`).
    pub fn norm_mm(
        &self,
        gpu: &Gpu,
        (streams, gain, norm): (Span, &str, Span),
        inject: Option<(Span, Span)>,
        name: &str,
        y: Span,
        count: usize,
    ) -> Result<bool> {
        let gain = self.get(gain);
        if self.device[name].norm_dense(gpu, (streams, gain, norm), inject, y, count)? {
            return Ok(true);
        }
        if let Some((code, values)) = inject {
            super::operators::hc::inject(gpu, streams, code, values, count)?;
        }
        super::operators::norm::fp32(gpu, streams, gain, norm, count * 4, [2048; 3])?;
        self.mm(gpu, name, norm, y, count)?;
        Ok(false)
    }
    /// Row-major FP32 activations. Only the HC code retains four extra
    /// write gates after the 256 inputs consumed by the up projection.
    pub fn mm(&self, gpu: &Gpu, name: &str, x: Span, y: Span, count: usize) -> Result<()> {
        let m = &self.device[name];
        // The indexer also projects a single row during drafting. The
        // unrolled short-tile BF16 reader has an exact one-row tail.
        if quant::plain(m.enc)
            && crate::ops::dispatch::shared(gpu)
            && matches!(m.blocks, None | Some(BlockKernel::Halves))
            && !(name.ends_with("_up.weight") && name.starts_with("hc_"))
        {
            return m.plane_rows(gpu, [x, y], count, m.cols);
        }
        let indexer = m.enc == BF16 && m.cols == 2048 && matches!(m.rows, 128 | 512);
        if count == 1 && !indexer {
            return m.project(gpu, x, y, 0);
        }
        let pitch = if name.ends_with("_up.weight") && name.starts_with("hc_") {
            260
        } else {
            m.cols
        };
        ensure!(
            x.size() >= 4 * count * pitch && y.size() >= 4 * count * m.rows,
            "invalid tile for {name}"
        );
        if matches!(m.blocks, Some(BlockKernel::Quant | BlockKernel::DraftRows))
            || m.wide16(gpu, count)
        {
            return m.quant_dense(gpu, x, y, count, pitch);
        }
        if quant::plain(m.enc)
            && matches!(m.blocks, None | Some(BlockKernel::Halves))
            && (count >= 32 || (m.enc == BF16 && m.rows.is_multiple_of(4)))
        {
            return m.plane_rows(gpu, [x, y], count, pitch);
        }
        // Both keep the sums of project_tile. Eight tokens per wave only pay
        // off on long tiles.
        if m.enc == Q5_K && count >= 32 && (m.cols, m.rows) == (8192, 260) {
            return gpu.grid(
                c"project_tile_q5_hc",
                &m.label,
                [65, count.div_ceil(8)],
                128,
                &mut [
                    m.data.into(),
                    x.into(),
                    y.into(),
                    u32::try_from(count)?.into(),
                    u32::try_from(pitch)?.into(),
                ],
            );
        }
        m.plane()?;
        let (elements, bytes) = m.enc.block();
        gpu.grid(
            c"project_tile",
            &m.label,
            [m.rows.div_ceil(4), count.div_ceil(4)],
            128,
            &mut [
                m.data.into(),
                x.into(),
                y.into(),
                u32::try_from(m.rows)?.into(),
                u32::try_from(m.cols)?.into(),
                m.kind.into(),
                u32::try_from(elements)?.into(),
                u32::try_from(bytes)?.into(),
                u32::try_from(count)?.into(),
                u32::try_from(pitch)?.into(),
            ],
        )
    }
}

mod embed;
mod load;
mod routed;
pub(super) use embed::Tokens;
pub(super) use load::Weights;
#[cfg(test)]
use load::read_weight_range;
mod schema;
mod units;
pub(super) use schema::compact_map;
use schema::kind;
pub(crate) use schema::{check_decoder, check_mtp};
#[cfg(test)]
mod tests;
