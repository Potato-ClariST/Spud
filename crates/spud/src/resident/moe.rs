//! Expert routing, CPU and GPU dispatch, and ordered reduction.
use super::operators::hc;
use super::operators::mix::{Mix, Order, Sink};
use super::{Exchange, Ops, Span, cpu, stream, weights};
use anyhow::{Result, ensure};

pub(super) struct Selected {
    pairs: Vec<(usize, usize)>,
    weights: Vec<f32>,
}

pub(super) enum Routing<'a> {
    Selected(Selected, Option<&'a mut super::residency::InlineCopies>),
    Batch {
        counts: Option<&'a mut [u32]>,
        ahead: Vec<stream::Batch>,
        prior: Option<&'a super::residency::InlineCopies>,
    },
}

impl Ops<'_> {
    pub(super) fn shared_expert(&self, out: Span) -> Result<()> {
        let (g, l, n) = (self.gpu, self.layer, self.n);
        let gate = self.work.floats(0, n * 512);
        let up = self.work.floats(n * 512, n * 512);
        let shared = n > 1
            && l.try_shared_q8_prompt(
                g,
                self.input,
                n,
                &[("ffn_gate_shexp.weight", gate), ("ffn_up_shexp.weight", up)],
            )?;
        if !shared {
            l.mm(g, "ffn_gate_shexp.weight", self.input, gate, n)?;
            l.mm(g, "ffn_up_shexp.weight", self.input, up, n)?;
        }
        #[cfg(test)]
        if shared {
            let [attention, experts] = g.diagnostics.shared_groups.get();
            g.diagnostics.shared_groups.set([attention, experts + 1]);
        }
        launch!(g, c"swiglu", n * 2, 256, gate, up);
        l.mm(g, "ffn_down_shexp.weight", gate, out, n)
    }

    pub(super) fn device_moe(
        &self,
        target: Option<(weights::quant::DeviceExperts, Span)>,
        status: Span,
    ) -> Result<()> {
        let (g, l, n) = (self.gpu, self.layer, self.n);
        let scores = self.work.floats(2048 * n, 256 * n);
        let gate = self.work.floats(2304 * n, n);
        let routes = self.work.floats(2320 * n, 16 * n);
        let out = self.work.floats(2336 * n, n * 9 * 2048);
        grid!(
            g,
            c"routed_gate",
            33,
            n,
            256,
            self.input,
            l.f32_router().unwrap(),
            scores,
            l.get("ffn_gate_inp_shexp.weight"),
            gate
        );
        weights::quant::DeviceExperts::select(target.map(|(w, _)| w), g, scores, routes, status)?;
        if let Some((w, q)) = target {
            let w = if let Some(ring) = &g.spill {
                ring.stage(l, w, routes)?
            } else {
                w
            };
            w.run_tracked(g, routes, q, out, Some(status))?;
        } else {
            ensure!(n == 1);
            let gu = self.work.floats(2336 + 9 * 2048, 2 * 4096);
            // The shared expert also uses the Q8_1 workspace. Its launches
            // precede the routed ones on the same stream.
            if l.expert_layout()?.drafts() {
                self.shared_expert(out.floats(0, 2048))?;
                l.draft_routed(g, self.input, routes, gu, out)?;
            } else {
                l.draft_any(g, self.input, routes, out)?;
            }
        }
        // Each token has its shared row first, then its eight ranks.
        Mix {
            rows: out.floats(2048, out.size() / 4 - 2048),
            far: None,
            order: Order::Router { pitch: 9 },
            weights: (routes.floats(8, 16 * n - 8), 16),
            shared: Some((out, 9 * 2048, gate)),
            n: 2048,
            top: 8,
        }
        .run(g, n, self.injected())
    }

    // Read the router once. Delay physical grouping until the new slot
    // map is published. The swap may reuse the pinned exchange as scratch.
    pub(super) fn select_short(
        &self,
        pinned: &mut Exchange,
        counts: &mut [u32],
    ) -> Result<Selected> {
        let (g, n) = (self.gpu, self.n);
        ensure!((2..128).contains(&n) && !g.policy.compact_routing);
        let router = self.input.floats(n * 2048, n * 256);
        self.layer
            .mm(g, "ffn_gate_inp.weight", self.input, router, n)?;
        let scores = &mut pinned.batch.data()[n * 2048..n * 2304];
        g.download("router.d2h", router, scores)?;
        let start = g.timer();
        let mut weights = vec![0.; n * 16];
        let pairs = select_routes(scores, &mut weights, Some(counts))?;
        g.record("router.select_logical", start, 0);
        Ok(Selected { pairs, weights })
    }

    pub(super) fn prefetch_layer(
        &self,
        stream: Option<&mut stream::Stream>,
        prior: Option<&super::residency::InlineCopies>,
    ) -> Result<Vec<stream::Batch>> {
        let (g, l) = (self.gpu, self.layer);
        let mut batches = Vec::new();
        if self.n >= 1024
            && g.policy.gpu_prompt_groups
            && g.quant.is_some()
            && let Some(stage) = stream
            && stage.slot_count() > crate::plan::STAGE_SLOTS
            && l.decode.is_some()
            // Only split tiles reorder the descriptors that prefetch relies on.
            && !(g.policy.split_mmq && l.expert_layout()?.adaptive(g, self.n))
        {
            let matrices = [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ]
            .map(|key| &l.host[key]);
            // Fixed grouping uses consecutive physical slots even if some
            // experts turn out to have no routes.
            let ids = (0..256 - matrices[0].first).collect::<Vec<_>>();
            for chunk in ids.chunks(g.policy.stage_triples).take(stage.slot_count()) {
                batches.push(stage.prepare_device(g, matrices, chunk, None, prior)?);
            }
        }
        Ok(batches)
    }
}
mod routes;
pub(super) use routes::*;
mod execute;
impl Ops<'_> {
    pub(super) fn prompt_gate(&self, gate: Span) -> Result<()> {
        let (g, l, n) = (self.gpu, self.layer, self.n);
        launch!(
            g,
            c"shared_gate",
            n,
            256,
            self.input,
            l.get("ffn_gate_inp_shexp.weight"),
            gate
        );
        Ok(())
    }

    /// The residual streams, with the factors of the current sublayer.
    pub(super) fn injected(&self) -> Sink {
        let factors = self.code.floats(256, self.code.size() / 4 - 256);
        Sink::Streams(self.streams, (factors, 260))
    }

    pub(super) fn mix_prompt(
        &self,
        shared: Span,
        (exchange, second): (Span, Option<Span>),
        gate: Span,
        mix_weights: Span,
        defer_inject: bool,
    ) -> Result<()> {
        let (g, n) = (self.gpu, self.n);
        Mix {
            rows: exchange,
            far: second.map(|tail| (exchange.size() / (2048 * 4), tail)),
            order: Order::Placed,
            weights: (mix_weights, 16),
            shared: Some((shared, 2048, gate)),
            n: 2048,
            top: 8,
        }
        .run(g, n, Sink::Rows(self.output))?;
        self.mix_inject(defer_inject)
    }

    /// `mix_prompt` for FP16 expert rows.
    pub(super) fn mix_half(
        &self,
        shared: Span,
        exchange: Span,
        gate: Span,
        mix_weights: Span,
        defer_inject: bool,
    ) -> Result<()> {
        launch!(
            self.gpu,
            c"p16_mix",
            self.n,
            256,
            shared,
            exchange,
            gate,
            mix_weights,
            self.output
        );
        self.mix_inject(defer_inject)
    }

    fn mix_inject(&self, defer: bool) -> Result<()> {
        let (g, n) = (self.gpu, self.n);
        if defer {
            return Ok(());
        }
        hc::inject(g, self.streams, self.code, self.output, n)
    }
}
