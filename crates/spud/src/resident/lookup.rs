//! Verified draft and prompt lookup for backends with staged KV. Only consumed tokens
//! enter the request-local index, including after a partially accepted round.
use super::sequence::Target;
use crate::resident::ngram::Index;
use anyhow::{Result, ensure};
use std::{collections::VecDeque, time::Instant};

/// Host elapsed time, with no additional GPU barriers. The next proposal
/// also waits for any previously queued prefix commit on the same stream.
#[derive(Default, serde::Serialize)]
struct DraftTime {
    rounds: usize,
    shortlist_rounds: usize,
    // Number of guesses that actually entered verification after filtering.
    widths: Vec<usize>,
    #[serde(skip)]
    dense: bool,
    // A bit for each of the last 32 rounds that proposed at least
    // four tokens. A set bit means the first four matched the target.
    #[serde(skip)]
    matched_four: u32,
    split_rounds: usize,
    batch_rows: usize,
    batches: usize,
    verified_rows: usize,
    proposal_s: f64,
    verification_s: f64,
}

impl DraftTime {
    fn first_batch(&self, rows: usize) -> usize {
        // Only pay for the full window upfront if enough recent rounds
        // would have required another target pass. A short first batch
        // leaves the rest of the proposal available on a match.
        if self.dense && rows > 4 && self.batch_rows > 4 {
            match self.matched_four.count_ones() {
                0..=4 => 3,
                5..=12 => 4,
                _ => self.batch_rows,
            }
        } else {
            self.batch_rows
        }
    }

    fn record_prefix(&mut self, proposed: usize, accepted: usize) {
        if self.dense && proposed >= 4 {
            self.matched_four = (self.matched_four << 1) | u32::from(accepted >= 4);
        }
    }
}

#[derive(serde::Serialize)]
pub(super) struct Lookup {
    #[serde(skip_serializing_if = "Option::is_none")]
    flash: Option<DraftTime>,
    #[cfg(feature = "dflash-eval")]
    #[serde(skip)]
    pub shortlist: Option<u16>,
    #[serde(skip)]
    state: Option<(Index, Vec<u32>)>,
    #[serde(skip)]
    pub pending: VecDeque<u32>,
    proposed: usize,
    accepted: usize,
}
impl Lookup {
    pub fn new(enabled: bool, prompt: &[u32], ctx: usize, flash: bool) -> Self {
        let state = enabled.then(|| {
            let mut ids = Vec::with_capacity(ctx);
            ids.extend_from_slice(prompt);
            (Index::new(), ids)
        });
        Self {
            flash: flash.then(|| DraftTime {
                widths: vec![0; 3],
                batch_rows: 3,
                ..Default::default()
            }),
            #[cfg(feature = "dflash-eval")]
            shortlist: None,
            state,
            pending: VecDeque::new(),
            proposed: 0,
            accepted: 0,
        }
    }
    #[cfg(feature = "dflash-eval")]
    pub fn draft_width(&mut self, guesses: usize, batch_rows: usize) {
        if let Some(time) = &mut self.flash {
            time.widths.resize(guesses + 1, 0);
            time.batch_rows = batch_rows;
        }
    }
    #[cfg(feature = "dflash-eval")]
    pub fn dense_draft_width(&mut self, guesses: usize, batch_rows: usize) {
        self.draft_width(guesses, batch_rows);
        if let Some(time) = &mut self.flash {
            time.dense = true;
        }
    }
    pub fn mode(&self) -> &'static str {
        if self.flash.is_some() {
            "dflash2"
        } else if self.state.is_some() {
            "ngram"
        } else {
            "off"
        }
    }
    /// The model returns the verified suffix plus one correction. None of the
    /// rejected inputs can reach the text parser or the prompt index.
    pub fn advance(
        &mut self,
        device: &mut impl Target,
        token: u32,
        left: usize,
        draw: impl Fn(usize) -> crate::ops::sample::Draw,
        terminal: impl Fn(u32) -> bool,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<bool> {
        #[cfg(feature = "dflash-eval")]
        if let Some(misses) = &mut self.shortlist {
            super::dflash::observe_id(misses, token);
        }
        if let Some((_, history)) = &mut self.state {
            history.push(token);
        }
        if !self.pending.is_empty() {
            return Ok(true);
        }
        if self.state.is_none() && self.flash.is_none() {
            return Ok(false);
        }
        let capacity = self.flash.as_ref().map_or(3, |t| t.widths.len());
        // Dense verification uses min(ceil(len / 16), 128) attention
        // partitions. Once saturated, crossing 16 tokens cannot change
        // the reduction tree. Recurrent targets keep their own boundary.
        let width = if self.flash.as_ref().is_some_and(|t| t.dense) && device.position() >= 2048 {
            left.min(capacity)
        } else {
            window(device.position(), left, capacity)
        };
        if width < 2 {
            return Ok(false);
        }
        let mut inputs = vec![token];
        if let Some((index, history)) = &mut self.state {
            let draft = index.propose_below(history, width - 1, u32::MAX, || {
                ensure!(!cancel(), "cancelled during lookup");
                Ok(())
            })?;
            inputs.extend_from_slice(draft);
        }
        #[cfg(feature = "dflash-eval")]
        if let Some(time) = &mut self.flash {
            let start = Instant::now();
            let compact = self.shortlist.is_some_and(super::dflash::compact_vocab);
            time.shortlist_rounds += usize::from(compact);
            inputs.extend(device.draft_window(token, width - 1, compact)?);
            time.proposal_s += start.elapsed().as_secs_f64();
            time.rounds += 1;
        }
        ensure!(inputs.len() <= width, "draft exceeds verification window");
        inputs.truncate(
            inputs
                .iter()
                .position(|&v| terminal(v))
                .unwrap_or(inputs.len()),
        );
        if let Some(time) = &mut self.flash {
            time.widths[inputs.len().saturating_sub(1)] += 1;
        }
        if inputs.len() < 2 {
            return Ok(false);
        }
        self.proposed += inputs.len() - 1;
        let start = self.flash.as_ref().map(|_| Instant::now());
        // Draw by absolute output position. Rejected suffixes never consume
        // random numbers, including a correction carried into the next round.
        let mut draws = [crate::ops::sample::GREEDY; 9];
        ensure!(inputs.len() <= draws.len());
        for (i, d) in draws.iter_mut().enumerate().take(inputs.len()) {
            *d = draw(i);
        }
        // Recurrent targets can only roll back three rows. Verify a wider
        // draft in successive groups. A correction ends this round, even
        // at a group boundary. No rejected suffix advances the target.
        let batch = self.flash.as_ref().map_or(3, |t| t.batch_rows);
        let initial = self
            .flash
            .as_ref()
            .map_or(batch, |t| t.first_batch(inputs.len()));
        let mut tokens = Vec::with_capacity(inputs.len());
        while tokens.len() < inputs.len() {
            let first = tokens.len();
            let n = batch_size(
                inputs.len() - first,
                if first == 0 { initial } else { batch },
            );
            let end = first + n;
            let verified =
                device.verify_window(&inputs[first..end], &draws[first..end], &mut cancel)?;
            ensure!(
                (1..=n).contains(&verified.len()),
                "invalid verified prefix length"
            );
            if let Some(time) = &mut self.flash {
                time.verified_rows += n;
                time.batches += 1;
            }
            tokens.extend(verified);
            if tokens.len() != end || end == inputs.len() || tokens.last() != inputs.get(end) {
                break;
            }
        }
        if let (Some(time), Some(start)) = (&mut self.flash, start) {
            time.verification_s += start.elapsed().as_secs_f64();
            time.record_prefix(inputs.len() - 1, tokens.len() - 1);
            time.split_rounds += usize::from(initial < batch);
        }
        self.accepted += tokens.len() - 1;
        self.pending.extend(tokens);
        Ok(true)
    }
}
/// Stay inside a single attention split count, including the anchor.
fn window(pos: usize, left: usize, capacity: usize) -> usize {
    (16 - pos % 16).min(left).min(capacity)
}

fn batch_size(left: usize, max: usize) -> usize {
    // Nano's verifier requires two or three rows, never a lone last row.
    if left == max + 1 {
        max - 1
    } else {
        left.min(max)
    }
}

#[test]
fn verify_window_respects_split_and_remaining_output() {
    assert_eq!(window(15, 10, 9), 1);
    assert_eq!(window(16, 10, 3), 3);
    assert_eq!(window(16, 1, 9), 1);
    assert_eq!(window(16, 10, 9), 9);
    assert_eq!(window(11, 10, 9), 5);
    for width in 2..=9 {
        let mut left = width;
        while left > 0 {
            let n = batch_size(left, 3);
            assert!((2..=3).contains(&n));
            left -= n;
        }
    }
}

#[test]
fn dense_prefix_tracks_eligible_rounds_only() {
    let mut t = DraftTime {
        dense: true,
        batch_rows: 9,
        ..Default::default()
    };
    for _ in 0..32 {
        t.record_prefix(3, 3);
    }
    assert_eq!(t.first_batch(9), 3);
    for _ in 0..8 {
        t.record_prefix(8, 4);
    }
    assert_eq!(t.first_batch(9), 4);
    for _ in 0..32 {
        t.record_prefix(8, 8);
    }
    assert_eq!(t.first_batch(9), 9);
    for _ in 0..32 {
        t.record_prefix(8, 3);
    }
    assert_eq!(t.first_batch(9), 3);
    for cap in 3..=9 {
        t.batch_rows = cap;
        for rows in 2..=9 {
            let mut left = rows;
            while left > 0 {
                let count = batch_size(
                    left,
                    if left == rows {
                        t.first_batch(rows)
                    } else {
                        cap
                    },
                );
                assert!((2..=cap).contains(&count));
                left -= count;
            }
        }
    }
    t.dense = false;
    assert_eq!(t.first_batch(9), 9);
}
