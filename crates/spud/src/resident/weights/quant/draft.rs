//! Routed experts of the native draft block. All 256 are resident. The device
//! router supplies bounded IDs in rank order, including on the nonfinite path.
use super::*;

impl ExpertLayout {
    pub(in crate::resident) fn draft_kernels(self) -> Option<[&'static CStr; 2]> {
        let gu = match self.gate {
            Q4_K => c"draft_gu_q4",
            Q5_K => c"draft_gu",
            Q6_K => c"draft_gu_q6",
            Q8_0 => c"draft_gu_q8",
            Q8_K => c"draft_gu_q8k",
            _ => return None,
        };
        let down = match self.down {
            Q4_K => c"draft_down_q4",
            Q5_K => c"draft_down",
            Q6_K => c"draft_down_q6",
            Q8_0 => c"draft_down_q8",
            Q8_K => c"draft_down_q8k",
            _ => return None,
        };
        self.paired().then_some([gu, down])
    }

    pub(in crate::resident) fn drafts(self) -> bool {
        self.draft_kernels().is_some()
    }
}

impl Layer {
    /// Eight routed experts after the shared one in `out`, for the triples
    /// with their own draft kernels.
    pub(in crate::resident) fn draft_routed(
        &self,
        g: &Gpu,
        input: Span,
        routes: Span,
        gu: Span,
        out: Span,
    ) -> Result<()> {
        let kernels = self
            .expert_layout()?
            .draft_kernels()
            .context("no draft kernels")?;
        let weights = self.quant_weights().context("missing draft experts")?;
        let out = out.floats(2048, 8 * 2048);
        draft_experts(g, weights, kernels, input, routes, gu, out)
    }

    /// Shared and routed draft experts of any encoding, using the target's
    /// decode grids with every expert in the VRAM prefix.
    pub(in crate::resident) fn draft_any(
        &self,
        g: &Gpu,
        input: Span,
        routes: Span,
        out: Span,
    ) -> Result<()> {
        let vram = self.quant_weights().context("missing draft experts")?;
        let shared = [
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ]
        .map(|name| &self.device[name]);
        let experts = DeviceExperts {
            layout: self.expert_layout()?,
            shared: shared.map(|m| m.data),
            shared_types: shared.map(|m| m.enc),
            vram,
            mapped: vram.map(|m| m.part(0, 0)),
            first: 256,
            slots: routes.part(0, 0),
            tables: None,
            window_cache: None,
        };
        pack(g, input, 2048, 2048, 1, 0, None)?;
        let q = g.quant.context("missing Q8_1 workspace")?;
        experts.run_tracked(g, routes, q, out, None)
    }
}

pub(in crate::resident) fn draft_experts(
    g: &Gpu,
    [gate, up, down]: [Span; 3],
    [gu_kernel, down_kernel]: [&'static CStr; 2],
    input: Span,
    routes: Span,
    gu: Span,
    out: Span,
) -> Result<()> {
    ensure!(
        input.size() >= 2048 * 4
            && routes.size() >= 8 * 4
            && gu.size() >= 8192 * 4
            && out.size() >= 8 * 2048 * 4
    );
    g.grid(
        gu_kernel,
        "draft_gu",
        [8 * 512 / 4, 2],
        128,
        &mut [
            gate.into(),
            up.into(),
            input.into(),
            gu.into(),
            routes.into(),
        ],
    )?;
    g.launch(
        c"swiglu",
        16,
        256,
        &mut [gu.into(), gu.floats(4096, 4096).into()],
    )?;
    g.launch(
        down_kernel,
        8 * 2048 / 4,
        128,
        &mut [down.into(), gu.into(), out.into(), routes.into()],
    )
}
