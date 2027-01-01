//! Single-stream resident execution of the UD graph. The reference owns no
//! device state. Append-only KV/index prefixes are immutable up to the cursor.

// Four byte indices per MMVQ source/destination word in ggml.hip and decode.hip.
const VERIFY_TILE: usize = 4;

macro_rules! launch {
    ($gpu:expr,$kernel:expr,$blocks:expr,$threads:expr,$($arg:expr),+ $(,)?) => {
        $gpu.launch($kernel,$blocks,$threads,&mut [$(crate::resident::gpu::Argument::from($arg)),+])?
    };
}

macro_rules! grid {
    ($gpu:expr,$kernel:expr,$blocks:expr,$rows:expr,$threads:expr,$($arg:expr),+ $(,)?) => {
        $gpu.grid($kernel,$gpu.label($kernel),[$blocks,$rows],$threads,&mut [$(crate::resident::gpu::Argument::from($arg)),+])?
    };
}

mod attention;
mod bandwidth;
mod cpu;
mod device_sample;
#[cfg(feature = "dflash-eval")]
pub(crate) mod dflash;
#[cfg(any(test, feature = "dflash-eval"))]
mod draft_window;
mod forward;
use device_sample::DeviceSampler;
use operators::sample::queue_top20;
mod gpu;
mod gqa;
mod lookup;
mod moe;
mod mtp;
pub(crate) mod nemochonk;
mod ngram;
mod sequence;
#[cfg(feature = "matrix-trial")]
pub(super) mod staging;
use sequence::verified_prefix;
mod auxiliary;
#[path = "../ops/mod.rs"]
pub(crate) mod operators;
mod ops;
mod ple;
mod profile;
mod prompt;
mod prompt_loan;
mod residency;
mod reuse;
mod run;
pub mod serve;
mod spill;
mod stream;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trace;
pub(crate) mod transformer;
mod vision;
pub(crate) fn check_projector(
    path: &std::path::Path,
    spec: &spud_format::ModelSpec,
) -> anyhow::Result<()> {
    vision::Projector::open(path, spec).map(drop)
}
mod weights;

pub(crate) use cpu::simd;
pub use run::{Options, run};
pub(crate) use weights::{check_decoder, check_mtp};
pub(crate) fn vision_supported(pack: &dyn spud_reference::WeightSource) -> bool {
    vision::supported(pack)
}

use crate::{chat, hip, plan};
use anyhow::{Context, Result, ensure};
use gpu::{Exchange, Gpu, Span};
use spud_format::graph::VOCAB;
use spud_reference::{Model, addresses};
use weights::{Layer, Tokens, Weights};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cursor {
    pos: usize,
    history: [u32; 2],
}
impl Cursor {
    const START: Self = Self {
        pos: 0,
        history: [chat::END; 2],
    };

    // The current EOT still sees its predecessors. Only the next lookup
    // observes the history cut. Recurrence and convolution keep advancing.
    fn consume(&mut self, id: u32) -> [u32; 3] {
        let window = [id, self.history[0], self.history[1]];
        self.history = if id == chat::END {
            Self::START.history
        } else {
            [id, self.history[0]]
        };
        self.pos += 1;
        window
    }
}
struct Checkpoint {
    cursor: Cursor,
    mutable: Vec<u8>,
}

struct Cache {
    basin: Option<gpu::basin::Basin>,
    values: plan::KvValue,
    mutable: Option<Span>,
    recurrence: Span,
    conv: Span,
    pending: Span,
    kv: Vec<Span>,
    blocks: Option<Span>,
    ctx: usize,
    #[cfg(test)]
    fp32: bool,
    #[cfg(test)]
    selection: Option<std::cell::RefCell<Vec<Vec<u32>>>>,
    #[cfg(test)]
    details: Option<std::cell::RefCell<trace::Details>>,
}
impl Cache {
    // These accessors are only used by the validated Qwen4 adapter.
    fn mutable(&self) -> Span {
        self.mutable.expect("Qwen4 mutable state")
    }
    fn blocks(&self) -> Span {
        self.blocks.expect("Qwen4 sparse index")
    }

    fn bind_mutable(&mut self, next: Span) {
        let r = self.recurrence.size();
        let c = self.conv.size();
        self.mutable = Some(next);
        self.recurrence = next.part(0, r);
        self.conv = next.part(r, c);
        self.pending = next.part(r + c, self.pending.size());
    }

    fn checkpoint(&self, cursor: Cursor) -> Result<Checkpoint> {
        let mut mutable = vec![0; self.mutable().size()];
        self.mutable().read(&mut mutable)?;
        Ok(Checkpoint { cursor, mutable })
    }
    fn restore(&self, checkpoint: &Checkpoint) -> Result<Cursor> {
        self.mutable().upload(&checkpoint.mutable)?;
        Ok(checkpoint.cursor)
    }
}

#[derive(Default)]
struct ShortPlacement {
    copies: Option<Box<residency::InlineCopies>>,
    moved: usize,
    retained: usize,
    elapsed: std::time::Duration,
}

enum PrefillPlacement<'a> {
    Standard,
    Promote(&'a mut ShortPlacement, &'a mut bool),
    Reuse(&'a mut residency::InlineCopies),
}

enum Prediction<'a> {
    Prefill(PrefillPlacement<'a>),
    Logits,
    /// Every window row, into the runtime's sampled logits buffer.
    SampledRows,
    DeviceDraw(DeviceSampler<'a>, &'a mut [u32]),
    Greedy(&'a mut u32),
    Window(&'a mut [u32]),
}

struct Runtime {
    prompt_pool: Option<Span>,
    prompt_work: Option<Span>,
    stream: Option<stream::Stream>,
    weights: Weights,
    draft_slab: Option<Span>,
    #[cfg(feature = "dflash-eval")]
    draft_taps: Option<Span>,
    cache: Cache,
    scratch: Span,
    pinned: Exchange,
    ple: Option<ple::Pipeline>,
    pool: rayon::ThreadPool,
    quantized: bool,
    route_counts: Option<Vec<Vec<u32>>>,
    cpu_calls: usize,
    gpu_calls: usize,
    tile: usize,
    overflow_triples: usize,
    // One status per router, consumed only after the prediction download.
    routing: Option<(gpu::Pinned, Span)>,
    mapped_histogram: [usize; 9],
    mapped_bytes: usize,
    window_cache: bool,
    cache_stats: residency::WindowStats,
    heat: Option<residency::Heat>,
    loan: Option<residency::Loan>,
    rolling_experts: bool,
    balance: Option<plan::balance::Split>,
    replica_pool: Option<Span>,
    draft_space: Option<residency::DraftSpace>,
    dynamic: residency::Dynamic,
    // Logits of sampled verify windows, allocated on first use.
    sampled_rows: Option<gpu::HostRows>,
    top20_temperature: Option<f32>,
    text_generation: bool,
    // Rust drops fields in declaration order. Streams and pinned owners
    // must retire before the device allocations and loaded modules.
    gpu: Gpu,
}

mod runtime;
impl Runtime {
    fn track_experts(&mut self) -> Result<()> {
        ensure!(
            self.stream.is_some() && self.tile >= 128,
            "expert promotion requires streamed experts and at least 128 staging rows"
        );
        self.recall()?;
        self.route_counts = Some(vec![vec![0; 256]; 40]);
        Ok(())
    }

    fn undo_promotions(&mut self) -> Result<()> {
        for layer in &mut self.weights.layers {
            layer.undo_promotions(&self.gpu, self.pinned.batch.bytes())?;
        }
        Ok(())
    }

    fn promote_experts(&mut self) -> Result<usize> {
        let counts = self
            .route_counts
            .take()
            .context("missing promotion history")?;
        self.weights
            .promote(&self.gpu, &counts, self.pinned.batch.bytes())
    }

    fn promote_elastic(
        &mut self,
        counts: &[Vec<u32>],
        cursor: Cursor,
        budget: usize,
    ) -> Result<(usize, residency::Copies)> {
        self.promote_elastic_cached(counts, cursor, budget, &residency::CacheSlots::new())
    }

    fn promote_elastic_cached(
        &mut self,
        counts: &[Vec<u32>],
        cursor: Cursor,
        budget: usize,
        previous: &residency::CacheSlots,
    ) -> Result<(usize, residency::Copies)> {
        ensure!(
            budget <= self.cache.ctx.saturating_sub(cursor.pos) && budget > 0,
            "expert reservation exceeds context"
        );
        self.recall()?;
        self.route_counts = None;
        let moved = self
            .weights
            .promote(&self.gpu, counts, self.pinned.batch.bytes())?;
        let copies = self.lend_cached(
            counts,
            cursor.pos + budget,
            previous,
            budget.saturating_sub(1),
        )?;
        Ok((moved, copies))
    }

    fn step(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        id: u32,
        predict: bool,
        tap: Option<&mut dyn FnMut(usize, Span) -> Result<()>>,
    ) -> Result<Vec<f32>> {
        self.chunk(pack, cursor, &[id], predict, tap, || Ok(()))
    }

    fn greedy_step(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        id: u32,
    ) -> Result<u32> {
        if !self.gpu.policy.fused_decode {
            return Ok(crate::best(&self.step(pack, cursor, id, true, None)?));
        }
        let mut token = 0;
        self.forward(
            pack,
            cursor,
            (&[id], &[]),
            Prediction::Greedy(&mut token),
            None,
            || Ok(()),
        )?;
        Ok(token)
    }

    fn buffers(&self, n: usize) -> [Span; 5] {
        let mut buffers = Self::split_buffers(self.scratch, n);
        if let Some(work) = self.prompt_work {
            buffers[4] = work;
        }
        buffers
    }

    fn split_buffers(s: Span, n: usize) -> [Span; 5] {
        let streams = s.floats(0, n * 8192);
        let code = s.floats(n * 8192, n * 260);
        // All inputs followed by all router scores for one D2H copy.
        let input = s.floats(n * 8704, n * (2048 + 256));
        let output = s.floats(n * 11008, n * 2048);
        let work = s.part(n * 13056 * 4, s.size() - n * 13056 * 4);
        [streams, code, input, output, work]
    }

    /// A tile commits one cursor. On error the caller must drain outstanding
    /// work and discard the partial state or restore a prior checkpoint.
    fn chunk(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        ids: &[u32],
        predict: bool,
        tap: Option<&mut dyn FnMut(usize, Span) -> Result<()>>,
        poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        self.chunk_with_next(pack, cursor, (ids, &[]), predict, tap, poll)
    }

    fn chunk_with_next(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        tiles: (&[u32], &[u32]),
        predict: bool,
        tap: Option<&mut dyn FnMut(usize, Span) -> Result<()>>,
        poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let prediction = if predict {
            Prediction::Logits
        } else {
            Prediction::Prefill(PrefillPlacement::Standard)
        };
        self.forward(pack, cursor, tiles, prediction, tap, poll)
    }
}

fn device_best(g: &Gpu, logits: Span, dst: Span) -> Result<u32> {
    queue_best(g, logits, dst, 1)?;
    let mut token = [0u32];
    g.download("token.d2h", dst, &mut token)?;
    ensure!(u64::from(token[0]) < VOCAB, "nonfinite logits");
    Ok(token[0])
}

fn queue_best(g: &Gpu, logits: Span, dst: Span, rows: usize) -> Result<()> {
    operators::sample::ordered_argmax(g, logits, dst, rows, VOCAB as usize)
}

struct Ops<'a> {
    gpu: &'a Gpu,
    layer: &'a Layer,
    streams: Span,
    code: Span,
    input: Span,
    output: Span,
    work: Span,
    pos: u32,
    n: usize,
}
