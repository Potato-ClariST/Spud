//! Host-only contract against the actual linked HIP code objects. No
//! checkpoint, profile or device is needed to check a new quantization.
use super::*;
use crate::ops::{dispatch::*, tests::formats::FORMATS};
#[cfg(not(feature = "matrix-trial"))]
use spud_format::layout::Encoding::*;
use spud_format::{
    capabilities::{self, MATRIX_ENCODINGS, Weight},
    graph::Role,
};

#[test]
fn linked_model_format_operations() -> Result<()> {
    use std::collections::BTreeSet;
    assert_eq!(FORMATS.len(), MATRIX_ENCODINGS.len());
    assert_eq!(FORMATS.iter().collect::<BTreeSet<_>>().len(), FORMATS.len());
    for (id, enc) in MATRIX_ENCODINGS.into_iter().enumerate() {
        ensure!(FORMATS.contains(&enc), "missing fixture for {enc:?}");
        ensure!(capabilities::dense_type(enc) == Some(id as u32));
        for family in ["Muse", "Qwen4", "Nano"] {
            let check = |op: &str, name: &'static CStr, abi: &str| -> Result<()> {
                let key = format!("{family} {enc:?} {op} {name:?}");
                let spec = kernel_spec(name).with_context(|| key.clone())?;
                ensure!(spec.signature == abi.as_bytes(), "{key}: wrong arguments");
                ensure!(spec.lds <= 65536, "{key}: LDS limit");
                ensure!(
                    matches!(spec.unit, Unit::Core | Unit::Mmq | Unit::Quants),
                    "{key}: missing shared module"
                );
                eprintln!(
                    "COVER {family},{enc:?},{op},{},{abi},{:?},{}",
                    name.to_str()?,
                    spec.unit,
                    spec.lds
                );
                Ok(())
            };
            let weight = |name, role, dims: &[u64]| -> Result<()> {
                let t = Weight {
                    name,
                    role,
                    encoding: enc,
                    dims,
                    stored_bytes: enc.bytes(dims)?,
                };
                let actual = match family {
                    "Muse" => capabilities::dense_kind(&t),
                    "Nano" => capabilities::nemochonk_kind(&t),
                    _ => capabilities::kind(&t),
                }
                .with_context(|| format!("{family} {enc:?} {name}"))?;
                ensure!(
                    actual == id as u32,
                    "{family} {enc:?} {name}: wrong type id"
                );
                Ok(())
            };
            weight("token_embd.weight", Role::Decoder, &[2048, 4096])?;
            weight("blk.3.attn_q.weight", Role::Decoder, &[2048, 512])?;
            weight("output.weight", Role::Decoder, &[2048, 4096])?;
            check("embedding", c"embed_rows", "ppupuuuuuuuuu")?;
            check("row_dot", vector_kernel(enc)?, "pppuuqu")?;
            check("multi_row_dot", window_kernel(enc)?, "pppuuu")?;
            if plain(enc) {
                check("float_input", c"op_float", "pppuuu")?;
            } else {
                check("gate_up", pair_kernel(enc)?, "ppppu")?;
            }
            check("prompt", tile_kernel(enc, true)?, "pppuuuup")?;
            check("short_prompt", tile_kernel(enc, false)?, "pppuuuup")?;
            if dense_layout(enc, false) != 0 {
                let (wide, _) = matrix_tile(enc, [2048, 512], 128, Schedule::Shared)?;
                check("mmq", wide, "pppuuuup")?;
            }
            let half = half_kernels(enc);
            check("half", half.whole[0], "pppuuuu")?;
            check("half_tail", half.whole[1], "pppuuuu")?;
            if family == "Qwen4" {
                weight(
                    "blk.3.ffn_gate_exps.weight",
                    Role::Expert,
                    &[2048, 512, 256],
                )?;
                weight("blk.3.ffn_up_exps.weight", Role::Expert, &[2048, 512, 256])?;
                weight(
                    "blk.3.ffn_down_exps.weight",
                    Role::Expert,
                    &[512, 2048, 256],
                )?;
                let [Some(gu), None] = Grids::gate_up(enc, enc)? else {
                    anyhow::bail!("missing gate for {enc:?}")
                };
                let down = Grids::down(enc)?;
                check("routed_gate_up", gu.routed, "ppppppupppu")?;
                check("routed_down", down.routed, "pppuppp")?;
                check("window_gate_up", gu.window, "pppu")?;
                check("window_down", down.window, "ppp")?;
                check("expert_half", half.expert[0], "pppuuupp")?;
                check("down_half", half.expert[1], "pppuuupp")?;
                check("gate_up_half", half.expert[2], "ppppuuuupp")?;
            } else if family == "Nano" {
                #[cfg(not(feature = "matrix-trial"))]
                if !matches!(
                    enc,
                    MXFP4 | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S
                ) {
                    continue;
                }
                weight("blk.6.ffn_up_exps.weight", Role::Expert, &[768, 4096, 512])?;
                weight(
                    "blk.6.ffn_down_exps.weight",
                    Role::Expert,
                    &[4096, 768, 512],
                )?;
                let [up, tu, hu] = slot_kernels(enc, true)?;
                let [dn, td, hd] = slot_kernels(enc, false)?;
                check("slot_up", up, "ppppuuuu")?;
                check("slot_down", dn, "ppppuuu")?;
                check("group_up", tu, "ppppuuuuuu")?;
                check("group_down", td, "ppppuuu")?;
                check("slot_half_up", hu, "ppppuuuuuuuu")?;
                check("slot_half_down", hd, "ppppuuuuu")?;
            }
        }
    }
    Ok(())
}

#[test]
fn mixed_expert_directions_are_independent() -> Result<()> {
    for gate in MATRIX_ENCODINGS {
        for up in MATRIX_ENCODINGS {
            let [first, second] = Grids::gate_up(gate, up)?;
            ensure!(first.unwrap().only == u32::from(gate != up));
            ensure!(second.map(|g| g.only) == (gate != up).then_some(2));
            for down in MATRIX_ENCODINGS {
                ensure!(capabilities::expert_triple(gate, up, down));
                Grids::down(down)?;
            }
        }
    }
    Ok(())
}
