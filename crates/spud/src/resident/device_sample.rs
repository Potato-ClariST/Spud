//! Device target selection for sampled single steps and speculative windows.
use super::*;
use crate::ops::sample;

#[derive(Clone, Copy)]
pub(super) struct DeviceSampler<'a> {
    pub params: &'a dyn Fn(usize) -> sample::Draw,
    pub penalties: (f32, f32),
    pub generated: &'a [u32],
}

impl DeviceSampler<'_> {
    pub(super) fn draw(
        self,
        gpu: &Gpu,
        logits: Span,
        code: Span,
        inputs: &[u32],
        verdicts: &mut [u32],
    ) -> Result<()> {
        let n = inputs.len();
        ensure!((1..=8).contains(&n) && verdicts.len() == n);
        let vocab = VOCAB as usize;
        let work = gpu.quant.context("missing device sampling scratch")?;
        let (freq, presence) = self.penalties;
        // Row i is consulted only after all preceding proposals matched.
        // The anchor already belongs to generated. Draws are indexed by
        // output position, so discarded rows cannot advance the RNG.
        if freq != 0. || presence != 0. {
            let mut history = self.generated.to_vec();
            for (i, &id) in inputs.iter().enumerate() {
                let row = logits.floats(i * vocab, vocab);
                if i != 0 {
                    history.push(id);
                }
                sample::penalties(gpu, row, work, &history, freq, presence)?;
            }
        }
        // Offline audit only. Reuse the per-row verdict buffer before the
        // sampler overwrites it. No second forward pass or extra RNG draw.
        #[cfg(feature = "t3-trace")]
        let audit = if n > 1 && std::env::var_os("SPUD_BENCH_MTP_TOP1").is_some_and(|v| v == "1") {
            let mut best = [0u32; 8];
            queue_best(gpu, logits, code, n)?;
            gpu.download("audit.top1.d2h", code, &mut best[..n])?;
            ensure!(best[..n].iter().all(|&id| u64::from(id) < VOCAB));
            Some(best)
        } else {
            None
        };
        let first = (self.params)(self.generated.len());
        let mut uniforms = [0.; 8];
        for (i, u) in uniforms[..n].iter_mut().enumerate() {
            *u = (self.params)(self.generated.len() + i).uniform;
        }
        sample::queue_rows(
            gpu,
            logits.floats(0, n * vocab),
            work,
            code,
            n,
            first,
            uniforms,
        )?;
        gpu.download("sample.ids.d2h", code, verdicts)?;
        ensure!(
            verdicts.iter().all(|&id| u64::from(id) < VOCAB),
            "nonfinite target logits"
        );
        #[cfg(feature = "t3-trace")]
        if let Some(best) = audit {
            // A mismatch invalidates every following speculative row.
            // Emit only categories, never prompt or generation IDs.
            for (i, &draft) in inputs[1..].iter().enumerate() {
                let selected = verdicts[i];
                let reason = match (draft == selected, draft == best[i], selected == best[i]) {
                    (true, true, _) => "accept_best",
                    (true, false, _) => "accept_other",
                    (false, true, _) => "reject_draw",
                    (false, false, true) => "reject_top",
                    (false, false, false) => "reject_other",
                };
                eprintln!("Vocab audit {i} {reason}");
                if draft != selected {
                    break;
                }
            }
        }
        Ok(())
    }
}

impl Runtime {
    pub(super) fn target_step(
        &mut self,
        pack: &dyn spud_reference::WeightSource,
        cursor: &mut Cursor,
        id: u32,
        sampler: Option<mtp::TargetSampler<'_>>,
    ) -> Result<u32> {
        match sampler {
            Some(mtp::TargetSampler::Host(draw)) => {
                let mut logits = self.step(pack, cursor, id, true, None)?;
                Ok(draw(&mut logits, &[]))
            }
            Some(mtp::TargetSampler::Device(draw)) => {
                let mut result = [0];
                self.forward(
                    pack,
                    cursor,
                    (&[id], &[]),
                    Prediction::DeviceDraw(draw, &mut result),
                    None,
                    || Ok(()),
                )?;
                Ok(result[0])
            }
            None => self.greedy_step(pack, cursor, id),
        }
    }
}
