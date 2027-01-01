use super::*;

// A few MiB that other programs hold across VRAM are enough to keep WDDM from
// placing slabs near 1 GiB. It moves each of them to system memory while DXGI
// still reports free budget. Smaller slabs fit between those blocks. Slabs of
// 64 MiB gained nothing over 128 MiB.
const SLAB: usize = 128 << 20;

/// Passes FP32 weights through and notes whether every value is a BF16 value.
pub(super) struct LowHalves<R> {
    input: R,
    offset: usize,
    bits: u8,
}
impl<R: std::io::Read> LowHalves<R> {
    pub fn new(input: R) -> Self {
        Self {
            input,
            offset: 0,
            bits: 0,
        }
    }
    pub fn zero(&self) -> bool {
        self.bits == 0
    }
}
impl<R: std::io::Read> std::io::Read for LowHalves<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let n = self.input.read(out)?;
        for (i, &b) in out[..n].iter().enumerate() {
            // Little-endian words: bytes 0 and 1 hold the lower half.
            self.bits |= if (self.offset + i) % 4 < 2 { b } else { 0 };
        }
        self.offset += n;
        Ok(n)
    }
}

pub struct Weights {
    pub layers: Vec<Layer>,
    pub global: Layer,
    pub host_bytes: usize,
}

#[cfg(test)]
pub(super) fn read_weight_range(
    input: &mut (impl Read + Seek),
    offset: u64,
    dst: &mut [u8],
) -> Result<()> {
    input.seek(SeekFrom::Start(offset))?;
    for chunk in dst.chunks_mut(8 << 20) {
        input.read_exact(chunk)?;
    }
    Ok(())
}

impl Weights {
    pub fn promote(&mut self, gpu: &Gpu, counts: &[Vec<u32>], staging: &mut [u8]) -> Result<usize> {
        ensure!(counts.len() == self.layers.len());
        let mut moved = 0;
        for (layer, row) in self.layers.iter_mut().zip(counts) {
            moved += layer.promote(gpu, row, staging)?;
        }
        Ok(moved)
    }

    pub fn load(
        pack: &dyn spud_reference::WeightSource,
        plan: &Placement,
        gpu: &mut Gpu,
    ) -> Result<Self> {
        let mut file = pack.reader()?;
        let mut weights = Self {
            layers: (0..pack.spec().num_layers)
                .map(|_| Layer::default())
                .collect(),
            global: Layer::default(),
            host_bytes: 0,
        };
        let started = std::time::Instant::now();
        let mut device_time = std::time::Duration::ZERO;
        let mut host_alloc = std::time::Duration::ZERO;
        let mut items = vec![];
        for t in &pack.inventory().tensors {
            match t.role {
                Role::Ple | Role::Mtp | Role::Vision => continue,
                _ => (),
            }
            let (layer, name) = if let Some(s) = t.name.strip_prefix("blk.") {
                let (id, name) = s.split_once('.').context("invalid layer")?;
                (Some(id.parse::<usize>()?), name)
            } else {
                (None, t.name.as_str())
            };
            let size = t.stored_bytes as usize;
            if plan.mapped_embedding != 0 && name == "token_embd.weight" {
                // Decode reads one row at a time. Keep the mapped allocation
                // alive alongside the GPU view, including during MTP prefill.
                ensure!(layer.is_none() && t.stored_bytes == plan.mapped_embedding);
                let mut storage = crate::resident::gpu::WeightBuffer::new(size, true)?;
                storage.read(file.as_mut(), t.offset)?;
                let data = storage.finish()?;
                let span = data.device().context("unmapped input embedding")?;
                let matrix = Matrix::view(t, name, kind(t)?, span, plan.kernels.rdna4);
                matrix.validate_upload()?;
                weights.global.device.insert(name.into(), matrix);
                weights.global.host.insert(
                    name.into(),
                    cpu::Matrix {
                        data,
                        overflow: None,
                        first: 0,
                        encoding: t.encoding,
                    },
                );
                continue;
            }
            let (first, split) = if t.role == Role::Expert {
                let layer = layer.context("expert layer")?;
                let first = plan.layer_experts(layer);
                ensure!(
                    (size / 256).is_multiple_of(32 * t.encoding.block().1),
                    "unaligned expert"
                );
                (first, first * (size / 256))
            } else {
                (0, size)
            };
            items.push((t, layer, name, kind(t)?, first, split));
        }
        let mut upload = |mut file: &mut dyn spud_reference::WeightReader| -> Result<usize> {
            // Group tensors in slabs without cutting tiles or rounding each
            // allocation up to the Windows device allocation granularity.
            let mut staging = crate::resident::gpu::WeightUploads::new()?;
            let mut items = items.as_slice();
            while !items.is_empty() {
                let (mut slab, mut count) = (0usize, 0);
                for item in items {
                    let stride = usize::try_from(crate::plan::slab_stride(item.5 as u64)?)?;
                    let end = slab.checked_add(stride).context("weight slab too large")?;
                    // A plain FP32 table can exceed one slab by itself.
                    if slab > 0 && end > SLAB {
                        break;
                    }
                    slab = end;
                    count += 1;
                }
                ensure!(count > 0, "resident tensor exceeds slab");
                let buffer = gpu.alloc(slab.max(1))?;
                let mut offset = 0;
                for &(t, layer, name, kind, _, split) in &items[..count] {
                    let dest = match layer {
                        Some(i) => &mut weights.layers[i],
                        None => &mut weights.global,
                    };
                    let data = buffer.part(offset, split);
                    offset += split;
                    file.seek(SeekFrom::Start(t.offset))?;
                    let mut matrix = Matrix::view(t, name, kind, data, plan.kernels.rdna4);
                    let tick = std::time::Instant::now();
                    matrix.validate_upload()?;
                    if plan.kernels.rdna4 && matrix.router(name) {
                        let mut input = LowHalves::new(&mut file);
                        staging.append(&mut input, buffer, offset - split, split)?;
                        matrix.mark_halves(input.zero());
                    } else {
                        #[cfg(feature = "matrix-trial")]
                        let order = layer
                            .and_then(|i| plan.startup.get(i))
                            .filter(|_| t.role == Role::Expert);
                        #[cfg(feature = "matrix-trial")]
                        if let Some(order) = order {
                            let mut loaded = 0;
                            for run in order.spans(t.stored_bytes as usize, true)? {
                                ensure!(run.len() <= split - loaded);
                                file.seek(SeekFrom::Start(
                                    t.offset
                                        .checked_add(run.start as u64)
                                        .context("expert offset")?,
                                ))?;
                                staging.append(
                                    &mut file,
                                    buffer,
                                    offset - split + loaded,
                                    run.len(),
                                )?;
                                loaded += run.len();
                            }
                            ensure!(loaded == split);
                        } else {
                            staging.append(&mut file, buffer, offset - split, split)?;
                        }
                        #[cfg(not(feature = "matrix-trial"))]
                        staging.append(&mut file, buffer, offset - split, split)?;
                    }
                    // Upload buffers coalesce contiguous tensors. Include every
                    // padding byte so a pending tail cannot shift the next matrix.
                    let padding = crate::plan::slab_stride(split as u64)? as usize - split;
                    if padding != 0 {
                        staging.append(&mut std::io::repeat(0), buffer, offset, padding)?;
                        offset += padding;
                    }
                    device_time += tick.elapsed();
                    dest.device.insert(name.into(), matrix);
                }
                items = &items[count..];
            }
            staging.finish()?;
            Ok(staging.copies)
        };
        // Keep HIP allocation on the owning thread. Give the reader only
        // exclusive byte slices into the final, stable expert allocations.
        // Only overlap when the verified file object has an independent
        // cursor. Otherwise wait for the host pass before using its reader.
        #[cfg(feature = "matrix-trial")]
        let mut parallel = if plan.parallel_load {
            let end = items
                .iter()
                .map(|(t, ..)| t.offset.saturating_add(t.stored_bytes))
                .max()
                .unwrap_or(0);
            reopen(file.as_ref(), end)
        } else {
            None
        };
        #[cfg(not(feature = "matrix-trial"))]
        let mut parallel: Option<std::fs::File> = None;
        let mut concurrent = None;
        let mut hosts: Vec<_> = items.iter().map(|_| (None, None)).collect();
        let host_read = std::thread::scope(|scope| -> Result<_> {
            let (tx, rx) = std::sync::mpsc::sync_channel::<(u64, crate::resident::gpu::WeightRead)>(
                if parallel.is_some() { items.len() } else { 1 },
            );
            let input = file.as_mut();
            let reader = std::thread::Builder::new()
                .name("spud-weight-reader".into())
                .spawn_scoped(scope, move || {
                    let mut elapsed = std::time::Duration::ZERO;
                    for (start, dst) in rx {
                        let tick = std::time::Instant::now();
                        dst.read(input, start)?;
                        elapsed += tick.elapsed();
                    }
                    Ok::<_, anyhow::Error>(elapsed)
                })?;
            for (&(t, layer, _, _, _, split), slot) in items.iter().zip(&mut hosts) {
                if t.role != Role::Expert {
                    continue;
                }
                let size = t.stored_bytes as usize;
                let host_start = plan.mirror_from.map_or(split, |low| {
                    low.saturating_sub(layer.unwrap()).div_ceil(40) * (size / 256)
                });
                ensure!(
                    host_start <= split && split <= size,
                    "invalid host expert range"
                );
                let n = size - host_start;
                let tick = std::time::Instant::now();
                let prefix = if plan.has_spill() {
                    plan.expert_tiers[layer.context("expert layer")?].mapped_experts * (size / 256)
                } else {
                    n
                };
                ensure!(prefix <= n);
                let data = slot.0.insert(crate::resident::gpu::WeightBuffer::new(
                    prefix,
                    plan.kernels.device_routing,
                )?);
                #[cfg(feature = "matrix-trial")]
                if let Some(order) = plan.startup.get(layer.context("expert layer")?) {
                    ensure!(host_start == split && prefix == n);
                    if prefix > 0
                        && tx
                            .send((t.offset, data.writer().partition(order.spans(size, false)?)))
                            .is_err()
                    {
                        break;
                    }
                    host_alloc += tick.elapsed();
                    weights.host_bytes += n;
                    continue;
                }
                if prefix > 0
                    && tx
                        .send((t.offset + host_start as u64, data.writer()))
                        .is_err()
                {
                    break;
                }
                if prefix < n {
                    let overflow = slot
                        .1
                        .insert(crate::resident::gpu::WeightBuffer::new(n - prefix, false)?);
                    if tx
                        .send((t.offset + (host_start + prefix) as u64, overflow.writer()))
                        .is_err()
                    {
                        break;
                    }
                }
                host_alloc += tick.elapsed();
                weights.host_bytes += n;
            }
            drop(tx);
            if let Some(device) = &mut parallel {
                concurrent = Some(upload(device)?);
            }
            reader
                .join()
                .map_err(|_| anyhow::anyhow!("weight reader panicked"))?
        })?;
        let host_elapsed = started.elapsed();
        let copies = match concurrent {
            Some(n) => n,
            None => upload(file.as_mut())?,
        };
        for (&(t, layer, name, _, first, split), host) in items.iter().zip(hosts) {
            let dest = match layer {
                Some(i) => &mut weights.layers[i],
                None => &mut weights.global,
            };
            if let (Some(storage), tail) = host {
                let mut data = storage.finish()?;
                let overflow = tail.map(|slot| slot.finish()).transpose()?;
                let tail_bytes = overflow.as_ref().map_or(0, |v| v.len());
                data.suffix(t.stored_bytes as usize - split - tail_bytes)?;
                dest.host.insert(
                    name.into(),
                    cpu::Matrix {
                        data,
                        overflow,
                        first,
                        encoding: t.encoding,
                    },
                );
            }
        }

        #[cfg(feature = "matrix-trial")]
        if !plan.startup.is_empty() {
            ensure!(plan.startup.len() == weights.layers.len());
            for (layer, order) in weights.layers.iter_mut().zip(&plan.startup) {
                if order.replacements() > 0 {
                    layer.slots = Some(order.slots.clone());
                }
            }
        }
        let pageable = weights
            .layers
            .iter()
            .flat_map(|layer| layer.host.values())
            .map(|m| {
                if m.data.pinned() {
                    m.host_bytes() - m.data.len()
                } else {
                    m.host_bytes()
                }
            })
            .sum::<usize>();
        if !plan.expert_tiers.is_empty() {
            ensure!(
                pageable as u64 == plan.weight_tiers.pageable,
                "pageable owner mismatch"
            );
        }
        ensure!(
            weights.host_bytes as u64
                + plan.mapped_embedding
                + plan.reserve.ple_cache_and_staging
                + plan.reserve.host_scratch
                == plan.host_required,
            "host placement mismatch"
        );
        eprintln!(
            "Startup weights {}",
            serde_json::json!({
                 "elapsed_s":started.elapsed().as_secs_f64(),"upload_copies":copies,"parallel":concurrent.is_some(),"host_alloc_s":host_alloc.as_secs_f64(),
                 "host_read_s":host_read.as_secs_f64(),"host_elapsed_s":host_elapsed.as_secs_f64(),"device_stage_s":device_time.as_secs_f64()
            })
        );
        Ok(weights)
    }
}

/// Reopening by handle preserves the checked file identity across renames.
/// No path lookup, and no shared cursor with the mapped expert reader.
#[cfg(feature = "matrix-trial")]
fn reopen(reader: &dyn spud_reference::WeightReader, end: u64) -> Option<std::fs::File> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use windows_sys::Win32::{
        Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE},
        Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile},
    };
    let (file, 0) = reader.direct_range(0, end).ok()?? else {
        return None;
    };
    // SAFETY: the original is borrowed for this call and the new synchronous
    // handle has a single File owner for the duration of the upload.
    let raw = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, 0) };
    if raw == INVALID_HANDLE_VALUE {
        return None;
    }
    Some(unsafe { std::fs::File::from_raw_handle(raw) })
}
