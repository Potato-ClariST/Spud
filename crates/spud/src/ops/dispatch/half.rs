use super::*;

/// A single exhaustive encoding table for whole matrices and routed
/// projections. The numeric suffixes follow the HIP IDs in dense_type.
pub(in crate::resident) struct HalfKernels {
    pub whole: [&'static CStr; 2],
    pub expert: [&'static CStr; 3],
}

pub(in crate::resident) fn half_kernels(enc: Encoding) -> HalfKernels {
    macro_rules! any {
        ($id:literal) => {
            HalfKernels {
                whole: [symbol!("p16_any_", $id), symbol!("p16_any_", $id, "_tail")],
                expert: [
                    symbol!("p16_expert_any_", $id),
                    symbol!("p16_down_any_", $id),
                    symbol!("p16_gate_up_any_", $id),
                ],
            }
        };
    }
    match enc {
        F32 => any!(0),
        F16 => any!(1),
        BF16 => any!(2),
        Q8_0 => HalfKernels {
            whole: [c"p16_q8", c"p16_q8_tail"],
            ..any!(3)
        },
        Q4_K => HalfKernels {
            whole: [c"p16_q4", c"p16_q4_tail"],
            expert: [c"p16_expert_q4", c"p16_down_q4", c"p16_gate_up_q4"],
        },
        Q5_K => HalfKernels {
            whole: [c"p16_q5", c"p16_q5_tail"],
            expert: [c"p16_expert_q5", c"p16_down_q5", c"p16_gate_up_q5"],
        },
        Q6_K => HalfKernels {
            whole: [c"p16_q6", c"p16_q6_tail"],
            expert: [c"p16_expert_q6", c"p16_down_q6", c"p16_gate_up_q6"],
        },
        IQ4_XS => HalfKernels {
            expert: [c"p16_expert_iq4", c"p16_down_iq4", c"p16_gate_up_iq4"],
            ..any!(7)
        },
        IQ4_NL => any!(8),
        Q8_K => any!(9),
        IQ3_XXS => any!(10),
        IQ2_S => any!(11),
        IQ3_S => any!(12),
        Q4_0 => any!(13),
        Q4_1 => any!(14),
        Q5_0 => any!(15),
        Q5_1 => any!(16),
        Q2_K => any!(17),
        Q3_K => any!(18),
        MXFP4 => any!(19),
        IQ2_XXS => any!(20),
        IQ2_XS => any!(21),
        IQ1_S => any!(22),
        IQ1_M => any!(23),
        NVFP4 => any!(24),
        Q1_0 => any!(25),
        Q2_0 => any!(26),
        TQ1_0 => any!(27),
        TQ2_0 => any!(28),
    }
}
