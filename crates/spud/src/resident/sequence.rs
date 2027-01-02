//! Shared transaction rules for direct GGUF decoders. KV layout, recurrence
//! rollback and projections belong to their respective model backends.
use super::{Gpu, Span, hip, lookup::Lookup, nemochonk, run, transformer, vision};
use anyhow::{Context, Result, ensure};
use std::time::Instant;

#[derive(Default, serde::Serialize)]
pub(crate) struct Peaks {
    pub vram: u64,
    pub dxgi_local: u64,
    pub dxgi_non_local: u64,
    pub min_host_free: u64,
    pub working_set: u64,
    pub private_bytes: u64,
    pub process_peak_working_set: u64,
    pub process_peak_commit: u64,
}

impl Peaks {
    pub fn update(&mut self, r: &hip::Readings) {
        self.vram = self.vram.max(r.hip_total.saturating_sub(r.hip_free));
        self.dxgi_local = self.dxgi_local.max(r.dxgi_used);
        self.dxgi_non_local = self.dxgi_non_local.max(r.dxgi_shared_used);
        self.min_host_free = if self.min_host_free == 0 {
            r.host_free
        } else {
            self.min_host_free.min(r.host_free)
        };
        self.working_set = self.working_set.max(r.working_set);
        self.private_bytes = self.private_bytes.max(r.private_bytes);
        self.process_peak_working_set = self.process_peak_working_set.max(r.peak_working_set);
        self.process_peak_commit = self.process_peak_commit.max(r.peak_commit);
    }
}

pub(super) fn guard(headroom: u64) -> Result<hip::Readings> {
    checked(hip::readings()?, headroom)
}

pub(super) fn checked(r: hip::Readings, headroom: u64) -> Result<hip::Readings> {
    run::guard(&r, headroom)?;
    ensure!(
        r.dxgi_shared_used <= r.dxgi_shared_budget,
        "live non-local DXGI budget exceeded"
    );
    Ok(r)
}

#[derive(Default)]
pub(super) struct GuardClock(Option<Instant>);
impl GuardClock {
    /// Check throughout long prompt kernels. Decode checks only at the first
    /// layer, including the first step after a request or workspace switch.
    pub fn due(&mut self, layer: usize, rows: usize, verify: bool) -> bool {
        if rows > 1 && !verify {
            return layer.is_multiple_of(8);
        }
        if layer != 0 || self.0.is_some_and(|t| t.elapsed().as_millis() < 250) {
            return false;
        }
        self.0 = Some(Instant::now());
        true
    }
}

pub(super) fn prepare_images(
    g: &mut Gpu,
    headroom: u64,
    projector: Option<&vision::Projector>,
    mut images: Vec<vision::Image>,
    space: &[Span],
    cancel: impl FnMut() -> bool,
) -> Result<()> {
    g.images.clear();
    if images.is_empty() {
        return Ok(());
    }
    g.sync_compute()?;
    guard(headroom)?;
    projector.context("image input requires --mmproj")?.encode(
        g,
        &mut images,
        space,
        headroom,
        cancel,
    )?;
    guard(headroom)?;
    g.images = images;
    Ok(())
}

/// A correction counts as a prediction, never as an input to commit.
pub(super) fn verified_prefix(inputs: &[u32], predictions: &[u32]) -> usize {
    debug_assert_eq!(inputs.len(), predictions.len());
    1 + inputs[1..]
        .iter()
        .zip(predictions)
        .take_while(|(a, b)| a == b)
        .count()
}

/// Borrow the first vocabulary row and sampler storage only for the draw.
/// Multi-row, speculative draws remain inside the respective verifier.
pub(super) struct Scores<'a> {
    pub gpu: &'a Gpu,
    pub row: Span,
    pub work: Span,
    pub id: Span,
}
pub(super) trait Device: Target {
    fn scores(&self) -> Scores<'_>;
    fn sample(&self, draw: crate::ops::sample::Draw) -> Result<u32> {
        let Scores { gpu, row, work, id } = self.scores();
        crate::ops::sample::pick(gpu, row, work, id, draw)
    }
    fn read_logits(&self, out: &mut [f32]) -> Result<()> {
        let row = self.scores().row;
        ensure!(row.size() / 4 == out.len());
        row.read(out)?;
        ensure!(out.iter().all(|v| v.is_finite()), "nonfinite logits");
        Ok(())
    }
    fn penalties(&self, history: &[u32], (freq, presence): (f32, f32)) -> Result<()> {
        let Scores { gpu, row, work, .. } = self.scores();
        crate::ops::sample::penalties(gpu, row, work, history, freq, presence)
    }
}

pub(super) trait Target {
    fn prepare_prompt(&mut self, _end: usize) {}
    fn position(&self) -> usize;
    fn tile(&self) -> usize;
    fn ingest(&mut self, ids: &[u32], logits: bool, cancel: impl FnMut() -> bool) -> Result<()>;
    fn save(&mut self) -> Result<()>;
    fn begin_decode(&mut self) -> Result<usize> {
        Ok(0)
    }
    fn sample_greedy_id(&self) -> Result<u32>;
    fn step_greedy(&mut self, id: u32, cancel: impl FnMut() -> bool) -> Result<u32> {
        self.ingest(&[id], true, cancel)?;
        self.sample_greedy_id()
    }
    fn verify_window(
        &mut self,
        ids: &[u32],
        draws: &[crate::ops::sample::Draw],
        cancel: impl FnMut() -> bool,
    ) -> Result<Vec<u32>>;
    #[cfg(feature = "dflash-eval")]
    fn draft_window(&self, _anchor: u32, _masks: usize, _compact: bool) -> Result<Vec<u32>> {
        anyhow::bail!("no draft attached")
    }
}

impl Target for transformer::Runtime {
    #[cfg(feature = "dflash-eval")]
    fn prepare_prompt(&mut self, end: usize) {
        if let Some(f) = &mut self.flash {
            f.prompt_end = end;
        }
    }
    fn sample_greedy_id(&self) -> Result<u32> {
        self.sample(crate::ops::sample::GREEDY)
    }
    fn position(&self) -> usize {
        self.position
    }
    fn tile(&self) -> usize {
        self.tile
    }
    fn ingest(&mut self, ids: &[u32], logits: bool, cancel: impl FnMut() -> bool) -> Result<()> {
        self.forward(ids, logits, cancel)
    }
    fn save(&mut self) -> Result<()> {
        self.checkpoint()
    }
    fn verify_window(
        &mut self,
        ids: &[u32],
        draws: &[crate::ops::sample::Draw],
        cancel: impl FnMut() -> bool,
    ) -> Result<Vec<u32>> {
        self.verify(ids, draws, cancel)
    }
    #[cfg(feature = "dflash-eval")]
    fn draft_window(&self, anchor: u32, masks: usize, compact: bool) -> Result<Vec<u32>> {
        self.propose(anchor, masks, compact)
    }
}

impl Target for nemochonk::Runtime {
    #[cfg(feature = "dflash-eval")]
    fn prepare_prompt(&mut self, end: usize) {
        if let Some(f) = &mut self.flash {
            f.prompt_end = end;
        }
    }
    #[cfg(feature = "dflash-eval")]
    fn draft_window(&self, anchor: u32, masks: usize, compact: bool) -> Result<Vec<u32>> {
        self.propose(anchor, masks, compact)
    }
    fn begin_decode(&mut self) -> Result<usize> {
        self.warm()
    }
    fn step_greedy(&mut self, id: u32, cancel: impl FnMut() -> bool) -> Result<u32> {
        self.greedy_step(id, cancel)
    }
    fn sample_greedy_id(&self) -> Result<u32> {
        self.sample(crate::ops::sample::GREEDY)
    }
    fn position(&self) -> usize {
        self.position
    }
    fn tile(&self) -> usize {
        self.tile
    }
    fn ingest(&mut self, ids: &[u32], logits: bool, cancel: impl FnMut() -> bool) -> Result<()> {
        self.forward(ids, logits, cancel)
    }
    fn save(&mut self) -> Result<()> {
        self.checkpoint()
    }
    fn verify_window(
        &mut self,
        ids: &[u32],
        draws: &[crate::ops::sample::Draw],
        cancel: impl FnMut() -> bool,
    ) -> Result<Vec<u32>> {
        self.verify(ids, draws, cancel)
    }
}

pub(super) fn decode_text(
    source: &dyn spud_reference::WeightSource,
    ids: &[u32],
) -> Result<String> {
    let special = source.spec().special_tokens;
    let mut text = Vec::new();
    for &id in ids
        .iter()
        .take_while(|&&id| id != special.eos && id != special.end)
    {
        text.extend(crate::tokenizer::piece(&source.inventory().tokenizer, id)?);
    }
    Ok(String::from_utf8_lossy(&text).into_owned())
}

pub(super) struct Generated {
    pub ids: Vec<u32>,
    pub prefill: f64,
    pub elapsed: f64,
    pub lookup: Lookup,
}

/// Both CLIs prefill complete tiles. The server additionally splits off the
/// final token for prefix reuse. Only recurrent state and logits differ here.
pub(super) fn generate(
    device: &mut impl Target,
    ids: &[u32],
    limit: usize,
    ngram: bool,
    stop: impl Fn(u32) -> bool,
) -> Result<Generated> {
    let start = Instant::now();
    ensure!(!ids.is_empty() && limit > 0 && device.tile() > 0 && (!ngram || device.tile() >= 3));
    let chunks = ids.chunks(device.tile());
    let count = chunks.len();
    for (i, chunk) in chunks.enumerate() {
        device.ingest(chunk, i + 1 == count, || false)?;
    }
    device.begin_decode()?;
    let mut lookup = Lookup::new(ngram, ids, ids.len() + limit, false);
    let prefill = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut out = Vec::new();
    let mut next = device.sample_greedy_id()?;
    loop {
        out.push(next);
        if out.len() == limit || stop(next) {
            break;
        }
        next = if lookup.advance(
            device,
            next,
            limit - out.len(),
            |_| crate::ops::sample::GREEDY,
            &stop,
            || false,
        )? {
            lookup
                .pending
                .pop_front()
                .context("empty verification result")?
        } else {
            device.step_greedy(next, || false)?
        };
    }
    Ok(Generated {
        ids: out,
        prefill,
        elapsed: start.elapsed().as_secs_f64(),
        lookup,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corrections_do_not_advance_the_committed_suffix() {
        let ids = [9, 41, 42];
        for (pred, n) in [([40, 41, 42], 1), ([41, 44, 45], 2), ([41, 42, 43], 3)] {
            assert_eq!(verified_prefix(&ids, &pred), n);
        }
    }
    #[test]
    fn only_prompt_chunks_repeat_the_live_budget_query() {
        let mut clock = GuardClock::default();
        assert!(clock.due(0, 1, false));
        assert!(!clock.due(8, 1, false));
        assert!(!clock.due(8, 3, true));
        assert!(clock.due(8, 128, false));
    }
    struct Mock {
        pos: usize,
        tiles: Vec<(usize, bool)>,
        verified: usize,
    }
    impl Target for Mock {
        fn position(&self) -> usize {
            self.pos
        }
        fn tile(&self) -> usize {
            4
        }
        fn ingest(&mut self, ids: &[u32], logits: bool, _: impl FnMut() -> bool) -> Result<()> {
            self.pos += ids.len();
            self.tiles.push((ids.len(), logits));
            Ok(())
        }
        fn save(&mut self) -> Result<()> {
            Ok(())
        }
        #[cfg(feature = "dflash-eval")]
        fn draft_window(&self, anchor: u32, masks: usize, _: bool) -> Result<Vec<u32>> {
            if anchor >= 100 {
                return Ok((1..=masks).map(|i| anchor + i as u32).collect());
            }
            assert_eq!(masks, 2);
            if anchor == 4 {
                Ok(vec![5, 6])
            } else {
                assert_eq!(anchor, 99);
                Ok(vec![7, 8])
            }
        }
        fn sample_greedy_id(&self) -> Result<u32> {
            Ok(4)
        }
        fn verify_window(
            &mut self,
            ids: &[u32],
            draws: &[crate::ops::sample::Draw],
            _: impl FnMut() -> bool,
        ) -> Result<Vec<u32>> {
            assert_eq!(draws.len(), ids.len());
            if ids[0] >= 100 {
                assert!((2..=3).contains(&ids.len()));
                let mut out = vec![];
                for (&id, draw) in ids.iter().zip(draws) {
                    assert_eq!(draw.uniform, self.pos as f32 / 16.);
                    self.pos += 1;
                    if self.pos == self.verified {
                        out.push(99);
                        break;
                    }
                    out.push(id + 1);
                }
                return Ok(out);
            }
            if draws[0].top != 1 {
                let row = self.verified;
                assert_eq!(ids, if row == 0 { &[4, 5, 6] } else { &[99, 7, 8] });
                // The previous pass rejected 6. Its unused third draw belongs
                // to the next prediction at the same absolute position.
                for (i, d) in draws.iter().enumerate() {
                    assert_eq!(d.uniform, (row * 2 + i + 1) as f32 / 8.);
                }
                self.pos += 2;
                self.verified += 1;
                return Ok(vec![ids[1], 99]);
            }
            assert_eq!(ids, &[4, 5, 6]);
            self.pos += 2;
            self.verified += 1;
            Ok(vec![5, 99])
        }
    }
    #[cfg(feature = "dflash-eval")]
    #[test]
    fn wide_draft_does_not_commit_past_a_chunk_correction() -> Result<()> {
        for guesses in 1..=8 {
            for stop in 1..=guesses + 2 {
                let mut model = Mock {
                    pos: 0,
                    tiles: vec![],
                    verified: stop,
                };
                let mut lookup = crate::resident::lookup::Lookup::new(false, &[], 16, true);
                lookup.draft_width(guesses, 3);
                assert!(lookup.advance(
                    &mut model,
                    100,
                    15,
                    |i| crate::ops::sample::Draw {
                        uniform: i as f32 / 16.,
                        ..crate::ops::sample::GREEDY
                    },
                    |_| false,
                    || false
                )?);
                let kept = stop.min(guesses + 1);
                assert_eq!(model.pos, kept);
                let expected: Vec<_> = (1..=kept)
                    .map(|i| if i == stop { 99 } else { 100 + i as u32 })
                    .collect();
                assert_eq!(lookup.pending, expected);
            }
        }
        Ok(())
    }
    #[cfg(feature = "dflash-eval")]
    #[test]
    fn sampled_correction_reuses_rejected_draw() -> Result<()> {
        let mut model = Mock {
            pos: 4,
            tiles: vec![],
            verified: 0,
        };
        let mut lookup = crate::resident::lookup::Lookup::new(false, &[], 16, true);
        for (offset, expected) in [4, 5, 99].into_iter().enumerate() {
            if offset > 0 {
                assert_eq!(lookup.pending.pop_front(), Some(expected));
            }
            assert!(lookup.advance(
                &mut model,
                expected,
                6 - offset,
                |i| crate::ops::sample::Draw {
                    top: 20,
                    uniform: (offset + i + 1) as f32 / 8.,
                    ..crate::ops::sample::GREEDY
                },
                |_| false,
                || false
            )?);
        }
        assert_eq!((model.pos, model.verified), (8, 2));
        assert_eq!(lookup.pending, [7, 99]);
        Ok(())
    }
    #[test]
    fn greedy_loop_emits_each_correction_once() -> Result<()> {
        let mut model = Mock {
            pos: 0,
            tiles: vec![],
            verified: 0,
        };
        let generated = generate(&mut model, &[1, 2, 3, 4, 5, 6, 1, 2, 3], 5, true, |v| {
            v == 99
        })?;
        assert_eq!(model.tiles, [(4, false), (4, false), (1, true)]);
        assert_eq!(generated.ids, [4, 5, 99]);
        assert_eq!((model.pos, model.verified), (11, 1));
        Ok(())
    }
}
