//! Experimental RadixArk Qwen4 DFlash2. Only target-confirmed rows enter
//! the draft window. The target always verifies the full vocabulary with Q8/Q8.
use super::*;
use chat::terminal;
use draft_window::{Schedule, Window};
use std::time::Instant;

pub(super) mod direct;
pub(super) mod direct_gguf;

#[cfg(test)]
#[path = "dflash/tests/formats.rs"]
mod format_tests;
mod graph;
mod linear;
mod source;
#[cfg(test)]
mod tests;
mod weights;
pub(crate) use source::{PINNED_BYTES, Source};

/// The Qwen checkpoint has a fixed manifest. Direct GGUF adapters read
/// these indices from the draft and use the very same capture kernel.
pub(super) struct Taps<'a> {
    pub layers: &'a [usize],
    pub hidden: usize,
}
impl Taps<'_> {
    pub const fn width(&self) -> usize {
        self.layers.len() * self.hidden
    }
    pub fn capture(&self, g: &Gpu, layer: usize, x: Span, dst: Span, rows: usize) -> Result<()> {
        let Some(j) = self.layers.iter().position(|&tap| tap == layer) else {
            return Ok(());
        };
        ensure!(
            rows > 0
                && self.hidden.is_multiple_of(256)
                && rows * self.width() * 4 <= dst.size()
                && rows * self.hidden * 4 <= x.size()
        );
        launch!(
            g,
            c"dflash_capture",
            rows * self.hidden / 256,
            256,
            x,
            dst,
            j as u32,
            self.layers.len() as u32,
            self.hidden as u32
        );
        Ok(())
    }
}
pub(super) const QWEN_TAPS: Taps<'static> = Taps {
    layers: &[20, 24, 28, 32, 36],
    hidden: 2048,
};
/// The selector rank and top-k are part of the checked DFlash2 format.
/// A draft can have a different vocabulary from another model family.
pub(super) fn select_bf16(
    g: &Gpu,
    [pred, succ]: [Span; 2],
    partial: Span,
    hidden: Span,
    ids: Span,
    anchor: u32,
    n: usize,
) -> Result<()> {
    let vocab = pred.size() / (256 * 2);
    ensure!((1..=8).contains(&n) && succ.size() == pred.size() && (anchor as usize) < vocab);
    launch!(
        g,
        c"dflash_select",
        1,
        256,
        partial,
        hidden,
        pred,
        succ,
        ids,
        anchor,
        n as u32,
        vocab as u32
    );
    Ok(())
}
pub(super) const HISTORY: usize = 2048;
// Causal 16:2 GQA with 128 channels. The two-stage path reuses the otherwise
// idle vocabulary buffer and preserves the key reduction order.
#[allow(clippy::too_many_arguments)]
fn causal_attention(
    g: &Gpu,
    [q, k, v]: [Span; 3],
    ring: Span,
    tmp: Span,
    logits: Span,
    pos: usize,
    n: usize,
    split: bool,
) -> Result<()> {
    if split && pos >= HISTORY {
        // The vocabulary is only written after the last layer.
        let scores = logits.floats(0, n * 16 * HISTORY);
        let scale = logits.floats(n * 16 * HISTORY, n * 16);
        grid!(
            g,
            c"dflash_scores",
            16,
            n * 16,
            256,
            q,
            k,
            ring,
            scores,
            pos as u32
        );
        launch!(g, c"dflash_softmax", n * 16, 256, scores, scale, pos as u32);
        grid!(
            g,
            c"dflash_values",
            4,
            n * 16,
            256,
            scores,
            scale,
            v,
            ring,
            tmp,
            pos as u32
        );
    } else {
        launch!(
            g,
            c"dflash_attn",
            n * 16,
            256,
            q,
            k,
            v,
            ring,
            tmp,
            pos as u32
        );
    }

    Ok(())
}

// One verification tile normally, two only for the wide state-image experiment.
pub(crate) const WIDTH: usize = if cfg!(feature = "dflash-wide") {
    8
} else {
    super::VERIFY_TILE
};
// Only the proposal head may skip rows. The target still scores its full vocabulary.
const PREFIX: usize = 49_152;
/// Track only confirmed tokens. An out-of-range anchor still uses the full
/// predecessor codebook; only the unverified draft projection can be trimmed.
pub(super) fn observe_id(misses: &mut u16, id: u32) {
    *misses = (*misses << 1) | u16::from(id as usize >= PREFIX);
}
pub(super) fn compact_vocab(misses: u16) -> bool {
    misses.count_ones() < 3
}
const TAP_WIDTH: usize = QWEN_TAPS.width();
// Full prompt checkpoint, temporary auxiliary checkpoint and weight staging.
pub(crate) const HOST_BYTES: u64 = (2 * graph::CACHE_BYTES + weights::STAGE) as u64;

/// Device bytes of a draft whose checkpoint loads `weights` bytes.
pub(crate) fn gpu_bytes(weights: u64, tile: u64) -> u64 {
    weights
        + (graph::CACHE_BYTES + graph::WORK_BYTES) as u64
        + tile.min(HISTORY as u64) * (TAP_WIDTH * 4) as u64
}

#[derive(Default, serde::Serialize)]
pub(super) struct Stats {
    width: usize,
    weight_bytes: usize,
    adaptive_window: bool,
    planned_rows: [usize; 8],
    passes_by_width: [usize; WIDTH],
    verify_s_by_width: [f64; WIDTH],
    mapped_bytes_by_width: [usize; WIDTH],
    rounds: usize,
    shortlist_rounds: usize,
    proposed: usize,
    accepted: usize,
    accepted_prefix: [usize; 8],
    verify_passes: usize,
    verified_rows: usize,
    prefill_s: f64,
    draft_s: f64,
    draft_calls_by_rows: [usize; 8],
    draft_s_by_rows: [f64; 8],
    verify_s: f64,
    catchup_s: f64,
    pub refreshed: usize,
    pub refresh_s: f64,
}

pub(super) struct Flash {
    graph: graph::Graph,
    ring: Span,
    taps: Span,
    versions: [Span; WIDTH],
    schedule: mtp::RefreshSchedule,
    window: Option<Window<8>>,
    weight_bytes: usize,
    pub(super) shortlist: bool,
    misses: u16,
    pub stats: Stats,
}

// A block contains an anchor and up to seven tentative inputs. A
// terminal can be predicted but never embedded as a target input.
fn inputs(anchor: u32, guesses: &[u32; 7], budget: usize) -> ([u32; 8], usize, usize) {
    let mut ids = [0; 8];
    ids[0] = anchor;
    let mut len = 1;
    let mut made = 0;
    for &id in guesses.iter().take(budget.saturating_sub(1)) {
        made += 1;
        if terminal(id) {
            break;
        }
        ids[len] = id;
        len += 1;
    }
    (ids, len, made)
}

fn can_continue(chunk: &[u32], block: &[u32], next: Option<u32>) -> bool {
    // A whole chunk can commit even with a mismatch on its final prediction.
    // Only consume the next proposed anchor if the target just delivered it.
    chunk.len() == block.len() && next.is_some() && block.last().copied() == next
}

impl Flash {
    pub fn load(
        rt: &mut Runtime,
        pack: &Model,
        p: &plan::Placement,
        source: &Source,
        adaptive_window: bool,
    ) -> Result<Self> {
        let weight_bytes = source.bytes;
        let weights = weights::load(rt, pack, source)?;
        let ring = rt.gpu.alloc(graph::CACHE_BYTES)?;
        ring.clear()?;
        let work = rt.gpu.alloc(graph::WORK_BYTES)?;
        let taps = rt.gpu.alloc(rt.tile.min(HISTORY) * TAP_WIDTH * 4)?;
        rt.draft_taps = Some(taps);
        let images = rt.gpu.alloc(p.reserve.verify_states as usize)?;
        let size = rt.cache.mutable().size();
        ensure!(rt.gpu.bytes as u64 == p.gpu_required && images.size() == size * WIDTH);
        Ok(Self {
            graph: graph::Graph::new(weights, work, ring),
            ring,
            taps,
            versions: std::array::from_fn(|i| images.part(i * size, size)),
            schedule: mtp::RefreshSchedule::default(),
            shortlist: false,
            misses: 0,
            weight_bytes,
            window: adaptive_window.then(|| Window::new(WIDTH)),
            stats: Stats::default(),
        })
    }

    pub fn observe(&mut self, id: u32) {
        observe_id(&mut self.misses, id);
    }

    fn use_shortlist(&self) -> bool {
        self.shortlist && compact_vocab(self.misses)
    }

    pub fn begin_turn(&mut self, n: usize) {
        self.misses = 0;
        if let Some(window) = &mut self.window {
            *window = Window::new(WIDTH);
        }
        self.stats = Stats {
            width: WIDTH,
            weight_bytes: self.weight_bytes,
            adaptive_window: self.window.is_some(),
            ..Stats::default()
        };
        self.schedule = mtp::RefreshSchedule::new(n);
    }

    pub fn checkpoint(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; self.ring.size()];
        self.ring.read(&mut bytes)?;
        Ok(bytes)
    }

    pub fn restore(&self, snapshot: Option<&[u8]>) -> Result<()> {
        if let Some(bytes) = snapshot {
            ensure!(bytes.len() == self.ring.size());
            self.ring.upload(bytes)
        } else {
            self.ring.clear()
        }
    }

    fn commit(
        &self,
        rt: &Runtime,
        pos: usize,
        n: usize,
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        ensure!((1..=rt.tile).contains(&n));
        // Capture packs the suffix at offset zero. RoPE and ring indexing
        // still need absolute positions, including any skipped rows.
        let rows = n.min(HISTORY);
        let start = pos + (n - rows);
        for offset in (0..rows).step_by(128) {
            poll()?;
            let size = 128.min(rows - offset);
            self.graph.commit(
                &rt.gpu,
                self.taps.floats(offset * TAP_WIDTH, size * TAP_WIDTH),
                start + offset,
                size,
            )?;
        }
        Ok(())
    }

    pub fn prefill(
        &mut self,
        rt: &Runtime,
        pos: usize,
        n: usize,
        poll: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let start = Instant::now();
        self.commit(rt, pos, n, poll)?;
        self.stats.prefill_s += start.elapsed().as_secs_f64();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn round(
        &mut self,
        rt: &mut Runtime,
        pack: &Model,
        cursor: &mut Cursor,
        anchor: u32,
        budget: usize,
        sampler: Option<DeviceSampler<'_>>,
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<Vec<u32>> {
        ensure!(sampler.is_none_or(|s| s.penalties == (0., 0.)));
        ensure!(!terminal(anchor) && budget > 0 && budget <= rt.cache.ctx - cursor.pos);
        let (uploads, elapsed) = self.schedule.update(
            rt,
            cursor.pos,
            budget,
            WIDTH,
            self.stats.verified_rows,
            None,
        )?;
        self.stats.refreshed += uploads;
        self.stats.refresh_s += elapsed;
        let compact = self.use_shortlist();
        let plan = self
            .window
            .as_mut()
            .map_or_else(|| Schedule::fixed(WIDTH), |w| w.schedule(compact));
        // All dependencies in the draft block are causal. Preserve the full
        // verification schedule, skipping only an unreachable suffix.
        // Keep one lookahead beyond the last input so that the scheduler
        // still observes a match or a miss on the final delivered token.
        let limit = if self.graph.options.trim {
            budget.min(plan.passes(budget).sum::<usize>() + 1)
        } else {
            budget
        };
        let start = Instant::now();
        let guesses = if limit > 1 {
            self.stats.shortlist_rounds += usize::from(compact);
            self.graph.propose(
                &rt.gpu,
                &rt.weights.global,
                cursor.pos,
                anchor,
                compact,
                limit.min(8),
            )?
        } else {
            [0; 7]
        };
        let (ids, n, made) = inputs(anchor, &guesses, limit);
        let draft_s = start.elapsed().as_secs_f64();
        self.stats.draft_s += draft_s;
        if limit > 1 {
            let bin = limit.min(8) - 1;
            self.stats.draft_calls_by_rows[bin] += 1;
            self.stats.draft_s_by_rows[bin] += draft_s;
        }
        self.stats.planned_rows[plan.passes(n).sum::<usize>() - 1] += 1;
        let mut out = Vec::with_capacity(n);
        for rows in plan.passes(n) {
            poll()?;
            let chunk = &ids[out.len()..out.len() + rows];
            let mapped = rt.mapped_bytes;
            let pos = cursor.pos;
            let start = Instant::now();
            // More than one target pass can commit in a round. Index the
            // second pass after the accepted first prefix, even on a short tail.
            let offset = out.len();
            let shifted = |i| (sampler.unwrap().params)(offset + i);
            let draw = sampler.map(|s| {
                mtp::TargetSampler::Device(DeviceSampler {
                    params: &shifted,
                    ..s
                })
            });
            let block = if chunk.len() == 1 {
                vec![rt.target_step(pack, cursor, chunk[0], draw)?]
            } else {
                rt.verify_with_sampler(pack, cursor, chunk, &mut self.versions, draw, &mut poll)?
            };
            let verify_s = start.elapsed().as_secs_f64();
            self.stats.verify_s += verify_s;
            self.stats.passes_by_width[rows - 1] += 1;
            self.stats.verify_s_by_width[rows - 1] += verify_s;
            self.stats.mapped_bytes_by_width[rows - 1] += rt.mapped_bytes - mapped;
            self.stats.verify_passes += 1;
            self.stats.verified_rows += chunk.len();
            let start = Instant::now();
            self.commit(rt, pos, block.len(), &mut poll)?;
            let catchup_s = start.elapsed().as_secs_f64();
            self.stats.catchup_s += catchup_s;
            if let Some(window) = &mut self.window {
                window.pass(rows, verify_s + catchup_s);
            }
            out.extend_from_slice(&block);
            if !can_continue(chunk, &block, ids[..n].get(out.len()).copied()) {
                break;
            }
        }
        let accepted = guesses[..made]
            .iter()
            .zip(&out)
            .take_while(|(a, b)| a == b)
            .count();
        if let Some(window) = &mut self.window {
            window.observe(accepted, made.min(out.len()), draft_s, limit.min(8));
        }
        self.stats.rounds += 1;
        self.stats.proposed += made;
        self.stats.accepted += accepted;
        self.stats.accepted_prefix[accepted] += 1;
        Ok(out)
    }
}
