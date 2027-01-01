use super::*;
use crate::resident::{DeviceSampler, mtp::TargetSampler};
impl Worker {
    pub(super) fn next_block(
        &mut self,
        options: &decode::Options<'_>,
        cursor: &mut Cursor,
        ids: &[u32],
        reply: &Reply,
    ) -> Result<Vec<u32>> {
        let decode::Options {
            request,
            n,
            limit,
            greedy,
            gpu_sampling,
            top20,
            speculative,
            ..
        } = *options;
        let i = ids.len() - n;
        let last = ids[n + i - 1];
        let before = cursor.pos;
        let host = self.rt.gpu.diagnostics.host_costs.clone();
        let mut draw = |row: &mut [f32], prefix: &[u32]| {
            let start = host.as_ref().map(|_| Instant::now());
            let id = if top20 && row.len() == 40 {
                request
                    .sampling
                    .pick_top20(row, ids.len() - n + prefix.len())
            } else {
                request.sampling.pick_row(row, &ids[n..], prefix)
            };
            if let (Some(costs), Some(start)) = (&host, start) {
                costs.borrow_mut().host("sample.draw", start, 0);
            }
            id
        };

        let device_draw = |position| request.sampling.device_draw(position);
        let sampler = if greedy {
            None
        } else if gpu_sampling {
            Some(TargetSampler::Device(DeviceSampler {
                params: &device_draw,
                penalties: request.sampling.penalties(),
                generated: &ids[n..],
            }))
        } else {
            Some(TargetSampler::Host(&mut draw))
        };
        let block = if speculative && i != 0 {
            let poll = || {
                ensure!(!reply.closed(), "client disconnected");
                Ok(())
            };
            if let Some(ngram) = &mut self.ngram {
                ngram.round(
                    &mut self.rt,
                    &self.pack,
                    cursor,
                    ids,
                    limit - i,
                    sampler,
                    poll,
                )?
            } else if let Some(draft) = &mut self.draft {
                draft.round_with_sampler(
                    &mut self.rt,
                    &self.pack,
                    cursor,
                    ids,
                    limit - i,
                    sampler,
                    poll,
                )?
            } else {
                #[cfg(feature = "dflash-eval")]
                {
                    self.flash.as_mut().unwrap().round(
                        &mut self.rt,
                        &self.pack,
                        cursor,
                        last,
                        limit - i,
                        match sampler {
                            Some(TargetSampler::Device(s)) => Some(s),
                            None => None,
                            _ => anyhow::bail!("sampled DFlash requires device draws"),
                        },
                        poll,
                    )?
                }
                #[cfg(not(feature = "dflash-eval"))]
                unreachable!()
            }
        } else {
            let id = self.rt.target_step(&self.pack, cursor, last, sampler)?;
            // Even sampled requests may be followed by a greedy extension.
            if let Some(draft) = &mut self.draft {
                draft.prefill(&mut self.rt, before, &[last], || Ok(()))?;
            }
            #[cfg(feature = "dflash-eval")]
            if let Some(flash) = &mut self.flash {
                flash.prefill(&self.rt, before, 1, || Ok(()))?;
            }
            vec![id]
        };

        Ok(block)
    }
}
