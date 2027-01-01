//! Verify the last emitted anchor and K proposals in one grouped target pass.
use super::*;
use sample::{Distribution, Sampling};
use std::collections::VecDeque;

#[derive(Default, serde::Serialize)]
pub(super) struct Stats {
    steps: u64,
    proposed: [u64; 4],
    checked: [u64; 4],
    accepted: [u64; 4],
}
fn distribution(
    d: &Device,
    s: &Sampling,
    history: &[u32],
    prefix: &[u32],
    row: usize,
    buf: &mut [f32],
) -> Result<Distribution> {
    d.logits_row(row, buf)?;
    s.distribution(buf, history, prefix)
}
impl Stats {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step(
        &mut self,
        d: &mut Device,
        k: usize,
        greedy: bool,
        s: &Sampling,
        history: &[u32],
        pending: &mut VecDeque<u32>,
        buf: &mut [f32],
        mut cancel: impl FnMut() -> bool,
    ) -> Result<()> {
        let mut tokens = [0u32; 5];
        tokens[0] = *history.last().unwrap();
        let mut proposals = Vec::with_capacity(k);
        d.with_draft(k, |d| {
            for j in 0..k {
                ensure!(!cancel(), "cancelled during draft");
                let q = if let Some(token) = d.proposal(tokens[j], j, greedy)? {
                    Distribution::point(token)
                } else {
                    distribution(d, s, history, &tokens[1..1 + j], 0, buf)?
                };
                tokens[j + 1] = q.draw(s.coin(history.len() + j, 0));
                proposals.push(q);
                self.proposed[j] += 1;
            }
            Ok(())
        })?;
        let inputs = &tokens[..=k];
        if greedy {
            let predictions = d.greedy_window(inputs, &mut cancel)?;
            let commit = crate::resident::verified_prefix(inputs, &predictions);
            ensure!(!cancel(), "cancelled before speculative commit");
            d.commit_prefix(inputs, commit)?;
            pending.extend(&predictions[..commit]);
            for j in 0..commit.min(k) {
                self.checked[j] += 1;
                self.accepted[j] += u64::from(j + 1 < commit);
            }
            self.steps += 1;
            return Ok(());
        }
        d.target(inputs, k + 1, true, &mut cancel)?;
        let mut commit = 1;
        for j in 0..=k {
            let p = distribution(d, s, history, &tokens[1..1 + j], j, buf)?;
            let pos = history.len() + j;
            if j == k {
                pending.push_back(p.draw(s.coin(pos, 3)));
                break;
            }
            self.checked[j] += 1;
            let (ok, id) =
                p.verify(&proposals[j], tokens[j + 1], s.coin(pos, 1), s.coin(pos, 2))?;
            pending.push_back(id);
            if !ok {
                break;
            }
            self.accepted[j] += 1;
            commit += 1;
        }
        ensure!(!cancel(), "cancelled before speculative commit");
        d.commit_prefix(inputs, commit)?;
        self.steps += 1;
        Ok(())
    }
}
