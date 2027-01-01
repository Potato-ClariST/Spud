//! Competitive 3-tier u16 MoE executor for NemoChonk.
//! A route event overlaps host validation with device-pointer execution.
//! Prefill: grouped multi-row execution with double-buffered pinned staging.
use super::*;
use crate::resident::gpu::{RouteMailbox, Staged, Transfer};
mod cache;
#[cfg(feature = "matrix-trial")]
mod demand;
mod group;
pub use cache::Cache;
use std::ffi::CStr;

// Resolve each direction separately. A GGUF layer may use different
// encodings for the up and down matrices, even within a single expert.
pub struct Kernels {
    one: [&'static CStr; 2],
    grouped: [&'static CStr; 2],
    half: [&'static CStr; 2],
    up_threads: usize,
    input_layout: u32,
}

impl Kernels {
    pub fn new(up: Encoding, down: Encoding) -> Result<Self> {
        use crate::resident::weights::quant::slot_kernels;
        #[cfg(not(feature = "matrix-trial"))]
        for enc in [up, down] {
            use Encoding::*;
            ensure!(
                matches!(
                    enc,
                    MXFP4 | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S
                ),
                "unsupported Nano expert encoding {enc:?}"
            );
        }
        let [one_up, tile_up, half_up] = slot_kernels(up, true)?;
        let [one_down, tile_down, half_down] = slot_kernels(down, false)?;
        Ok(Self {
            one: [one_up, one_down],
            grouped: [tile_up, tile_down],
            half: [half_up, half_down],
            up_threads: if up == Encoding::MXFP4 { 128 } else { 256 },
            input_layout: linear::even_layout(up),
        })
    }
}

pub struct RouteConfig {
    pub experts: usize,
    pub top: usize,
    pub scale: f32,
    pub sigmoid: bool,
    pub norm: bool,
    pub bias_on_logits: bool,
}

impl RouteConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        g: &Gpu,
        logits: Span,
        bias: Option<Span>,
        rows: usize,
        ids: Span,
        weights: Span,
        record: Option<Span>,
    ) -> Result<()> {
        ensure!(
            (1..=65536).contains(&self.experts)
                && (1..=16.min(self.experts)).contains(&self.top)
                && self.scale.is_finite()
                && self.scale > 0.
        );
        ensure!(
            rows > 0
                && rows <= logits.size() / 4 / self.experts
                && rows <= ids.size() / 2 / self.top
                && rows <= weights.size() / 4 / self.top
                && bias.is_none_or(|b| b.size() >= self.experts * 4)
        );
        ensure!(record.is_none_or(|s| s.size() >= rows * self.top * 4));
        let flags = u32::from(self.sigmoid)
            | (u32::from(self.norm) << 1)
            | (u32::from(self.bias_on_logits) << 2);
        launch!(
            g,
            c"op_route_biased",
            rows,
            256,
            logits,
            ptr(bias),
            ids,
            weights,
            self.experts as u32,
            self.top as u32,
            self.scale.to_bits(),
            flags,
            ptr(record)
        );
        Ok(())
    }
}

/// Slot-remappable device pointer tables (logical u16 -> device address or 0 for Pageable).
pub struct ExpertTable {
    pub kernels: Kernels,
    pub cache: Option<Cache>,
    pub up_ptrs: Span,
    pub down_ptrs: Span,
    pub up_host: Vec<u64>,
    pub down_host: Vec<u64>,
    pub vram: usize,
    pub mapped: usize,
    pub pageable: usize,
    pub up_bytes: usize,
    pub down_bytes: usize,
}

impl ExpertTable {
    pub fn sync_ptrs(&self) -> Result<()> {
        self.up_ptrs.upload(&self.up_host)?;
        self.down_ptrs.upload(&self.down_host)
    }
    fn span_of(&self, id: usize) -> (Span, Span) {
        (
            /* SAFETY: the expert table retains the owning slabs. */
            unsafe { Span::from_addr(self.up_host[id], self.up_bytes) },
            /* SAFETY: the expert table retains the owning slabs. */
            unsafe { Span::from_addr(self.down_host[id], self.down_bytes) },
        )
    }
    #[allow(dead_code)]
    pub fn update_slot(&mut self, id: usize, up_ptr: u64, down_ptr: u64) -> Result<()> {
        ensure!(id < self.up_host.len());
        self.up_host[id] = up_ptr;
        self.down_host[id] = down_ptr;
        self.up_ptrs.part(id * 8, 8).upload(&[up_ptr])?;
        self.down_ptrs.part(id * 8, 8).upload(&[down_ptr])
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct TrafficStats {
    #[cfg(feature = "matrix-trial")]
    pub demand: [u64; 2],
    pub vram_hits: u64,
    pub mapped_hits: u64,
    pub pageable_hits: u64,
    pub promotion_bytes: u64,
    pub staged_bytes: u64,
    pub mapped_bytes: u64,
    pub pageable_bytes: u64,
}

pub struct Work<'a> {
    pub verify: bool,
    /// The router records IDs and finite-weight errors for one read before commit.
    pub recorded: bool,
    pub mailbox: &'a std::cell::RefCell<RouteMailbox>,
    pub ids: Span,
    pub weights: Span,
    pub x_q8: Span,
    pub inter_q8: Span,
    pub branches: Span,
    pub slots: Span,
}

pub struct Executor<'a> {
    pub table: &'a ExpertTable,
    pub mapped: &'a [crate::resident::gpu::HostWeights],
    pub pageable_up: &'a [u8],
    pub pageable_down: &'a [u8],
    pub lat: usize,
    pub inter: usize,
    pub top: usize,
    pub clamp: f32,
}

impl Executor<'_> {
    /// One activation row through its experts. All ranks take their matrices
    /// from the address table, or one `rank` takes a staged pair.
    fn launch_pair(
        &self,
        g: &Gpu,
        staged: Option<(Span, Span, usize)>,
        work: &Work,
        skip: usize,
    ) -> Result<()> {
        let (up, down, ids, rank, ranks) = match staged {
            Some((up, down, rank)) => (up, down, None, rank, 1),
            None => (
                self.table.up_ptrs,
                self.table.down_ptrs,
                Some(work.ids),
                skip,
                self.top,
            ),
        };
        grid!(
            g,
            self.table.kernels.one[0],
            self.inter / 32,
            ranks,
            self.table.kernels.up_threads,
            up,
            ptr(ids),
            work.x_q8,
            work.inter_q8,
            self.lat as u32,
            self.inter as u32,
            rank as u32,
            self.clamp.to_bits()
        );
        grid!(
            g,
            self.table.kernels.one[1],
            self.lat.div_ceil(4),
            ranks,
            128,
            down,
            ptr(ids),
            work.inter_q8,
            work.branches,
            self.inter as u32,
            self.lat as u32,
            rank as u32
        );
        Ok(())
    }

    /// The branches of `rows` tokens by their routing weights.
    fn mix(&self, g: &Gpu, work: &Work, rows: usize, out: Span) -> Result<()> {
        mix::Mix {
            rows: work.branches,
            far: None,
            order: mix::Order::Router { pitch: self.top },
            weights: (work.weights, self.top),
            shared: None,
            n: self.lat,
            top: self.top,
        }
        .run(g, rows, mix::Sink::Rows(out))
    }

    fn enqueue_miss(&self, ring: &mut Transfer, id: usize) -> Result<Staged> {
        let t = self.table;
        if t.up_host[id] != 0 {
            return cache::pinned(
                ring,
                self.mapped,
                t.mapped_index(id)?,
                t.up_bytes,
                t.down_bytes,
            );
        }
        cache::pageable(
            ring,
            self.pageable_up,
            self.pageable_down,
            t.page_index(id),
            t.up_bytes,
            t.down_bytes,
        )
    }

    /// Direct routes stay entirely on device. When pageable weights require
    /// host routes anyway, overlap up to two mapped misses with the VRAM jobs.
    pub fn decode_one(
        &self,
        g: &Gpu,
        x: Span,
        out: Span,
        work: &Work,
        stage: Option<&mut [Transfer; 2]>,
        stats: &mut TrafficStats,
    ) -> Result<()> {
        let t = self.table;
        t.check_cache()?;
        ensure!(
            self.lat.is_multiple_of(32)
                && self.inter.is_multiple_of(32)
                && self.top <= 16
                && work.ids.size() >= self.top * 2
                && work.weights.size() >= self.top * 4
                && work.x_q8.size() >= (self.lat / 32) * 36
                && work.inter_q8.size() >= self.top * (self.inter / 32) * 36
                && work.branches.size() >= self.top * self.lat * 4
                && out.size() >= self.lat * 4
        );
        if work.recorded {
            ensure!(t.direct());
            linear::blocks(
                g,
                x,
                self.lat,
                self.lat,
                1,
                t.kernels.input_layout,
                None,
                work.x_q8,
            )?;
            self.launch_pair(g, None, work, 0)?;
            return self.mix(g, work, 1, out);
        }
        let mut mailbox = work.mailbox.borrow_mut();
        mailbox.publish(work.ids, work.weights, self.top)?;
        linear::blocks(
            g,
            x,
            self.lat,
            self.lat,
            1,
            t.kernels.input_layout,
            None,
            work.x_q8,
        )?;
        let bytes = mailbox.receive(self.top)?;
        let mut ranks = [(0, 0); 16];
        let mut count = 0;
        let mut mapped = 0;
        for (rank, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let id = u16::from_le_bytes(*pair) as usize;
            ensure!(id < t.up_host.len(), "route id out of bounds");
            if t.resident(id) {
                stats.vram_hits += 1;
                continue;
            }
            ranks[count] = (rank, id);
            count += 1;
            let size = (t.up_bytes + t.down_bytes) as u64;
            if t.up_host[id] != 0 {
                mapped += 1;
                stats.mapped_hits += 1;
                stats.mapped_bytes += size;
            } else {
                stats.pageable_hits += 1;
                stats.pageable_bytes += size;
            }
        }
        let copy_mapped = mapped <= 2 && stage.is_some() && !self.mapped.is_empty();
        let mut n = 0;
        let mut mask = 0;
        for j in 0..count {
            let (rank, id) = ranks[j];
            if t.up_host[id] != 0 {
                if !copy_mapped {
                    continue;
                }
                stats.staged_bytes += (t.up_bytes + t.down_bytes) as u64;
            }
            mask |= 1 << rank;
            ranks[n] = (rank, id);
            n += 1;
        }
        let mut stage = stage;
        let mut pending = [None, None];
        for (i, &(_, id)) in ranks[..n].iter().take(2).enumerate() {
            pending[i] =
                Some(self.enqueue_miss(&mut stage.as_mut().context("missing staging")?[i], id)?);
        }
        self.launch_pair(g, None, work, mask)?;
        for (i, &(rank, _)) in ranks[..n].iter().enumerate() {
            let ring = &mut stage.as_mut().context("missing staging")?[i % 2];
            ring.consume(
                pending[i % 2].take().context("missing copy")?,
                None,
                |dev| {
                    self.launch_pair(
                        g,
                        Some((
                            dev.part(0, t.up_bytes),
                            dev.part(t.up_bytes, t.down_bytes),
                            rank,
                        )),
                        work,
                        0,
                    )
                },
            )?;
            if i + 2 < n {
                pending[i % 2] = Some(self.enqueue_miss(ring, ranks[i + 2].1)?);
            }
        }
        self.mix(g, work, 1, out)
    }
}
