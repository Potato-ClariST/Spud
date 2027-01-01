//! Measured schedules. Do not infer a quantization from the pack name.
//! Individual kernels still check the tensor shape, layout and available slots.
use super::MatrixTrial;
use crate::resident::gpu::Gpu;
use spud_format::{Inventory, graph::Role, layout::Encoding};

fn projections(inv: &Inventory) -> impl Iterator<Item = Encoding> + '_ {
    inv.tensors
        .iter()
        .filter(|t| t.role == Role::Expert && t.name.ends_with("ffn_up_exps.weight"))
        .map(|t| t.encoding)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::resident) enum MoeSchedule {
    PlainRead,
    Verify,
    VerifySmall,
    Nano,
}

impl MoeSchedule {
    pub(in crate::resident) fn enabled() -> bool {
        crate::ops::decode::Trial::portable_default()
            && std::env::var_os("SPUD_MOE_DEFAULTS").as_deref() != Some(std::ffi::OsStr::new("0"))
    }

    pub(in crate::resident) fn qwen(inv: &Inventory, two: bool) -> Option<Self> {
        Self::qwen_types(projections(inv), two)
    }

    fn qwen_types(types: impl Iterator<Item = Encoding>, two: bool) -> Option<Self> {
        use Encoding::*;
        let types: Vec<_> = types.collect();
        let has = |enc| types.contains(&enc);
        let only = |allow: &[Encoding]| types.iter().all(|e| allow.contains(e));
        if !two {
            return (has(IQ4_XS) && only(&[IQ4_XS, Q5_K])).then_some(Self::PlainRead);
        }
        if (has(Q4_K) && only(&[Q4_K, Q5_K]))
            || (has(IQ3_S) && only(&[IQ3_XXS, IQ3_S, IQ4_XS, Q4_K]))
        {
            Some(Self::Verify)
        } else if has(IQ3_S)
            && has(IQ2_S)
            && only(&[IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K])
        {
            Some(Self::VerifySmall)
        } else {
            None
        }
    }

    pub(in crate::resident) fn nano(inv: &Inventory) -> bool {
        Self::nano_types(projections(inv))
    }
    fn nano_types(types: impl Iterator<Item = Encoding>) -> bool {
        use Encoding::*;
        let mut iq2 = false;
        for e in types {
            iq2 |= e == IQ2_S;
            if !matches!(e, IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S) {
                return false;
            }
        }
        iq2
    }

    fn flags(self) -> &'static str {
        match self {
            Self::PlainRead => "economy,read24,recent,sticky",
            Self::Verify | Self::VerifySmall => {
                "dot,compact,pair,two,window-formats,prompt-fast,verify-adapt"
            }
            Self::Nano => "dot,compact,pair,two,reuse,read32,recent,pair-wide",
        }
    }
    pub(in crate::resident) fn install(self, gpu: &mut Gpu) -> anyhow::Result<()> {
        gpu.policy.matrix = MatrixTrial::parse(self.flags())?;
        // Reproduce the measured matrix run without overlaying a second row policy.
        gpu.policy.decode = Default::default();
        eprintln!("Matrix schedule: gfx1201 {self:?} {}", self.flags());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Encoding::*;
    #[test]
    fn choose_by_tensor_and_mode() {
        let pick = |types: &[Encoding], two| MoeSchedule::qwen_types(types.iter().copied(), two);
        assert_eq!(pick(&[Q4_K, Q5_K], true), Some(MoeSchedule::Verify));
        assert_eq!(
            pick(&[IQ3_XXS, IQ3_S, IQ4_XS, Q4_K], true),
            Some(MoeSchedule::Verify)
        );
        assert_eq!(
            pick(&[IQ3_S, IQ2_S, IQ1_M], true),
            Some(MoeSchedule::VerifySmall)
        );
        assert_eq!(pick(&[IQ4_XS, Q5_K], false), Some(MoeSchedule::PlainRead));
        assert_eq!(pick(&[IQ4_XS, Q5_K], true), None);
        assert_eq!(pick(&[Q4_K, Q5_K], false), None);
        assert_eq!(pick(&[IQ3_S, BF16], true), None);
        assert_eq!(pick(&[], true), None);
        assert!(MoeSchedule::nano_types([IQ2_S, IQ3_XXS, IQ1_M].into_iter()));
        assert!(!MoeSchedule::nano_types([IQ2_S, MXFP4].into_iter()));
        assert!(!MoeSchedule::nano_types(std::iter::empty()));
    }
    #[test]
    fn reproduce_measured_combinations() -> anyhow::Result<()> {
        let load = |p: MoeSchedule| MatrixTrial::parse(p.flags());
        let plain = load(MoeSchedule::PlainRead)?;
        assert!(
            plain.economy && plain.reuse && plain.recent && plain.sticky && plain.read_ways == 24
        );
        let verify = load(MoeSchedule::Verify)?;
        assert!(verify.window_formats && verify.adapt && verify.read_ways == 0);
        let nano = load(MoeSchedule::Nano)?;
        assert!(nano.pair_wide && nano.recent && nano.read_ways == 32);
        Ok(())
    }
}
