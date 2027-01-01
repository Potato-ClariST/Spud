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
    widths: [usize; 3],
    verified_rows: usize,
    proposal_s: f64,
    verification_s: f64,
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
            flash: flash.then(DraftTime::default),
            #[cfg(feature = "dflash-eval")]
            shortlist: None,
            state,
            pending: VecDeque::new(),
            proposed: 0,
            accepted: 0,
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
        let width = window(device.position(), left);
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
            if inputs.len() >= 2 {
                time.verified_rows += inputs.len();
            }
        }
        if inputs.len() < 2 {
            return Ok(false);
        }
        self.proposed += inputs.len() - 1;
        let start = self.flash.as_ref().map(|_| Instant::now());
        // Draw by absolute output position. Rejected suffixes never consume
        // random numbers, including a correction carried into the next round.
        let mut draws = [crate::ops::sample::GREEDY; 3];
        for (i, d) in draws.iter_mut().enumerate().take(inputs.len()) {
            *d = draw(i);
        }
        let tokens = device.verify_window(&inputs, &draws[..inputs.len()], cancel)?;
        if let (Some(time), Some(start)) = (&mut self.flash, start) {
            time.verification_s += start.elapsed().as_secs_f64();
        }
        ensure!(
            (1..=inputs.len()).contains(&tokens.len()),
            "invalid verified prefix length"
        );
        self.accepted += tokens.len() - 1;
        self.pending.extend(tokens);
        Ok(true)
    }
}
/// Stay inside a single attention split count, including the anchor.
fn window(pos: usize, left: usize) -> usize {
    (16 - pos % 16).min(left).min(3)
}

#[test]
fn verify_window_respects_split_and_remaining_output() {
    assert_eq!(window(15, 10), 1);
    assert_eq!(window(16, 10), 3);
    assert_eq!(window(16, 1), 1);
}
