//! Load and execute the MTP draft layer.
use super::*;
use crate::resident::weights::quant::Hc;

impl Draft {
    pub(super) fn load(
        rt: &mut Runtime,
        pack: &dyn spud_reference::WeightSource,
        slab: Span,
    ) -> Result<Self> {
        let block = Layer::load_mtp(pack, slab)?;
        let ctx = rt.cache.ctx;
        // Only the one unfinished pooled key is mutable in this QSA layer.
        let pending = rt.gpu.alloc(512)?;
        pending.clear()?;
        let cache = Cache {
            basin: None,
            values: plan::KvValue::Q8,
            mutable: Some(pending),
            pending,
            ctx,
            recurrence: pending.part(0, 0),
            conv: pending.part(0, 0),
            kv: vec![rt.gpu.alloc(ctx * plan::KvValue::Q8.row_bytes())?],
            blocks: Some(rt.gpu.alloc(ctx / 4 * 512)?),
            #[cfg(test)]
            fp32: false,
            #[cfg(test)]
            selection: None,
            #[cfg(test)]
            details: None,
        };
        Ok(Self {
            shared_eh: false,
            block,
            cache,
            shortlist: None,
        })
    }

    // Catch-up needs only the new KV and index row. The next input after
    // verification comes from the target, never from a rejected draft.
    pub(super) fn run(
        &self,
        rt: &mut Runtime,
        pos: usize,
        tokens: &[u32],
        h: Span,
        scratch: Span,
        prediction: DraftOutput,
    ) -> Result<Vec<f32>> {
        let n = tokens.len();
        // Proposal writes precede the target forward guard. Never advance
        // into a borrowed draft row or use the window-cache part of scratch.
        if rt.draft_space.is_some()
            && rt
                .loan
                .as_ref()
                .is_some_and(|loan| pos + n > loan.protected_end)
        {
            rt.recall()?;
        }
        let scratch = if rt.draft_space.is_some() && rt.loan.is_some() {
            scratch.part(0, scratch.size().min(plan::balance::WORK))
        } else {
            scratch
        };
        ensure!(
            (1..=DRAFT_TILE).contains(&n)
                && scratch.size() >= n * (13056 + 8192 + 16384) * 4
                && n <= rt.tile
                && pos + n <= self.cache.ctx
                && tokens.iter().all(|&id| u64::from(id) < VOCAB)
                && h.size() == 8192 * n * 4
        );
        let cache_only = matches!(prediction, DraftOutput::Cache | DraftOutput::CacheRows(_));
        ensure!(cache_only || n == 1);
        let [streams, code, input, output, work] = Runtime::split_buffers(scratch, n);
        let (g, l) = (&rt.gpu, &self.block);
        let hidden = work.floats(0, n * 8192);
        // On proposal two, h is the preceding draft's streams. Consume it
        // before embed overwrites them. Target rows are always read-only.
        let gain = l.get("nextn.hnorm.weight");
        operators::norm::fp32(g, h, gain, hidden, n, [8192, 8192, 0])?;
        let input_ids = if let DraftOutput::Proposal { ids, index, .. } = prediction
            && index > 0
        {
            Tokens::Rows(ids.part((index - 1) * 4, 4), 1)
        } else if let DraftOutput::CacheRows(ids) = prediction {
            Tokens::Rows(ids, n)
        } else if n <= 4 {
            Tokens::inline(tokens)?
        } else {
            code.upload(tokens)?;
            Tokens::Rows(code, n)
        };
        rt.weights.global.embed(g, input_ids, streams)?;
        // Use the same projected rows as the target at image pad positions.
        g.inject_images(pos, n, streams)?;
        let gain = l.get("nextn.enorm.weight");
        operators::norm::fp32(g, streams, gain, streams, n, [2048, 8192, 0])?;
        if self.shared_eh
            && l.encoding("nextn.eh_proj.weight") == spud_format::layout::Encoding::Q5_K
        {
            // Use the same dot order for one-token proposals, catch-up
            // and prompt tiles so serial replay reconstructs the draft KV.
            let q = g.quant.context("packed draft scratch")?;
            let w = l.get("nextn.eh_proj.weight");
            ensure!(q.size() >= n * 320 * 36 && w.size() == 2048 * 16 * 176);
            grid!(g, c"pack_eh", 80, n, 128, streams, hidden, q);
            grid!(g, c"shared_eh", 512, n, 128, w, q, streams);
        } else {
            let pairs = work.floats(n * 8192, n * 16384);
            operators::hc::pairs(g, (streams, 8192), hidden, pairs, 2048, 4, n)?;
            l.mm(g, "nextn.eh_proj.weight", pairs, streams, 4 * n)?;
        }
        let op = Ops {
            gpu: g,
            layer: l,
            streams,
            code,
            input,
            output,
            work,
            pos: pos as u32,
            n,
        };
        let packed = op.read(Hc::Attention)?;
        op.sparse(0, &self.cache, packed, cache_only)?;
        if cache_only {
            return Ok(Vec::new());
        }
        operators::hc::inject(g, streams, code, output, 1)?;
        op.read(Hc::Ffn)?;
        // Retain each draft's router status until the joint readback.
        let index = match prediction {
            DraftOutput::Proposal { index, .. } => index,
            _ => 0,
        };
        let (_, status) = rt.routing.as_ref().context("draft needs device routing")?;
        op.device_moe(None, status.part(index * 4, 4))?;
        op.read(Hc::Output)?;
        if let DraftOutput::Proposal {
            ids,
            index,
            extra,
            margin,
        } = prediction
        {
            // For adaptive pairs the margins sit two words after their
            // IDs. A third prediction can reuse that space after readback.
            let dst = ids.part(index * 4, if margin { 12 } else { 4 });
            if let Some(extra) = extra {
                rt.weights
                    .global
                    .draft_indexed(g, input, work, dst, extra)?;
            } else if let Some(list) = self.shortlist {
                rt.weights.global.draft_best(g, input, work, dst, list)?;
            } else {
                rt.weights.global.mv(g, "output.weight", input, work)?;
                queue_best(g, work, dst, 1)?;
            }
            return Ok(Vec::new());
        }
        #[cfg(test)]
        {
            rt.weights.global.mv(g, "output.weight", input, work)?;
            let mut logits = vec![0f32; VOCAB as usize];
            work.read(&mut logits)?;
            ensure!(logits.iter().all(|x| x.is_finite()));
            ensure!(
                rt.routing.as_mut().unwrap().0.bytes()[..4] == [0; 4],
                "nonfinite draft router"
            );
            Ok(logits)
        }
        #[cfg(not(test))]
        unreachable!()
    }

    #[cfg(test)]
    pub(super) fn step(
        &self,
        rt: &mut Runtime,
        pos: usize,
        tokens: &[u32],
        h: &mut [f32],
        prediction: DraftOutput,
    ) -> Result<Vec<f32>> {
        let streams = rt.buffers(tokens.len())[0];
        ensure!(size_of_val(h) == streams.size());
        streams.upload(h)?;
        let output = self.run(rt, pos, tokens, streams, rt.scratch, prediction)?;
        if !output.is_empty() {
            streams.read(h)?;
            ensure!(h.iter().all(|x| x.is_finite()));
        }
        Ok(output)
    }

    #[cfg(test)]
    pub(super) fn live_bytes(&self, pos: usize) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for span in [
            self.cache.pending,
            self.cache.kv[0].part(0, pos * self.cache.values.row_bytes()),
            self.cache.blocks().part(0, pos / 4 * 512),
        ] {
            let offset = bytes.len();
            bytes.resize(offset + span.size(), 0);
            span.read(&mut bytes[offset..])?;
        }
        Ok(bytes)
    }
}
