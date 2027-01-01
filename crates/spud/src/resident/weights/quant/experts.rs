use super::*;
impl Layer {
    pub fn shared_q8(&self) -> Option<[Span; 3]> {
        let shared = [
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ]
        .map(|name| &self.device[name]);
        shared
            .iter()
            .zip([(2048, 512), (2048, 512), (512, 2048)])
            .all(|(m, shape)| {
                m.enc == Q8_0
                    && matches!(m.blocks, Some(BlockKernel::Quant))
                    && (m.cols, m.rows) == shape
            })
            .then(|| shared.map(|m| m.data))
    }

    pub fn expert_layout(&self) -> Result<ExpertLayout> {
        ExpertLayout::new(
            self.encoding("ffn_gate_exps.weight"),
            self.encoding("ffn_up_exps.weight"),
            self.encoding("ffn_down_exps.weight"),
        )
    }

    pub fn quant_weights(&self) -> Option<[Span; 3]> {
        let [a, b, c] = [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ]
        .map(|name| &self.device[name]);
        self.expert_layout().ok().map(|_| [a.data, b.data, c.data])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLayout {
    pub(super) gate: Encoding,
    pub(super) up: Encoding,
    pub(super) down: Encoding,
}

pub(in crate::resident) fn expert_bytes(enc: Encoding) -> usize {
    let (elements, bytes) = enc.block();
    2048 * 512 / elements * bytes
}

impl ExpertLayout {
    pub const REFERENCE: Self = Self {
        gate: IQ4_XS,
        up: IQ4_XS,
        down: Q4_K,
    };
    pub fn new(gate: Encoding, up: Encoding, down: Encoding) -> Result<Self> {
        ensure!(
            spud_format::capabilities::expert_triple(gate, up, down),
            "unsupported expert triple {gate:?}/{up:?}/{down:?}"
        );
        Ok(Self { gate, up, down })
    }
    pub fn strides(self) -> [usize; 3] {
        [self.gate, self.up, self.down].map(expert_bytes)
    }
    /// One encoding for gate and up, which the paired kernels need.
    pub(super) fn paired(self) -> bool {
        self.gate == self.up
    }
    pub(in crate::resident) fn paired_iq4(self, g: &Gpu, tokens: usize) -> bool {
        self == Self::REFERENCE
            && g.expert_kernels(tokens).width == 64
            && (g.policy.paired_mmq || g.policy.indexed_mmq)
            && !g.policy.split_mmq
            && !g.adaptive_mmq()
    }
    pub(in crate::resident) fn adaptive(self, g: &Gpu, tokens: usize) -> bool {
        (g.adaptive_mmq() || g.policy.paired_mmq || g.policy.split_mmq || g.policy.indexed_mmq)
            && g.expert_kernels(tokens).width == 64
            && self.paired()
            && [self.gate, self.down]
                .iter()
                .all(|e| matches!(e, Q4_K | Q5_K | Q6_K))
    }
    pub(super) fn kernels(self, base: ExpertKernels) -> Result<ExpertKernels> {
        if self == Self::REFERENCE {
            return Ok(base);
        }
        let wide = base.width == 64;
        let part =
            |enc| Ok::<_, anyhow::Error>((enc, vector_kernel(enc)?, tile_kernel(enc, wide)?));
        Ok(ExpertKernels {
            width: base.width,
            gate: part(self.gate)?,
            up: part(self.up)?,
            down: part(self.down)?,
            fused: false,
        })
    }
}

pub(super) type Part = (Encoding, &'static CStr, &'static CStr);

// Keep geometry, quantization layout and kernel names together. The layer
// overrides the base format but keeps the scheduler’s tile width.
#[derive(Clone, Copy)]
pub(crate) struct ExpertKernels {
    pub width: usize,
    pub(super) gate: Part,
    pub(super) up: Part,
    pub(super) down: Part,
    pub(super) fused: bool,
}

impl ExpertKernels {
    /// The reference triple packs its prompt operands like the CPU dots.
    pub(super) fn aligned(&self) -> bool {
        (self.gate.0, self.up.0, self.down.0) == (IQ4_XS, IQ4_XS, Q4_K)
    }
}

pub(crate) const REFERENCE: ExpertKernels = ExpertKernels {
    width: 16,
    gate: (IQ4_XS, c"mmvq_iq4", c"mmq_iq4"),
    up: (IQ4_XS, c"mmvq_iq4", c"mmq_iq4"),
    down: (Q4_K, c"mmvq_q4", c"mmq_q4"),
    fused: false,
};

pub(super) const WIDE_64: ExpertKernels = ExpertKernels {
    width: 64,
    gate: (IQ4_XS, c"mmvq_iq4", c"mmq_iq4_64"),
    up: (IQ4_XS, c"mmvq_iq4", c"mmq_iq4_64"),
    down: (Q4_K, c"mmvq_q4", c"mmq_q4_64"),
    fused: false,
};

impl Gpu {
    pub(crate) fn expert_kernels(&self, tokens: usize) -> ExpertKernels {
        if self.policy.wide_experts && tokens >= 128 {
            return WIDE_64;
        }
        #[cfg(all(test, feature = "replay"))]
        {
            self.policy.trial
        }
        #[cfg(not(all(test, feature = "replay")))]
        {
            REFERENCE
        }
    }
}
