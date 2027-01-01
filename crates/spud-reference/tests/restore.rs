//! Opt-in tests against the converted UD pair. No model files enter the tree.
use anyhow::{Context, Result};
use spud_reference::{Pack, Scalar, State, addresses};
use std::{env, path::PathBuf};

#[test]
#[ignore = "requires SPUD_TEST_MODEL and a previously verified UD pack"]
fn restore_partial_block() -> Result<()> {
    let path = PathBuf::from(env::var_os("SPUD_TEST_MODEL").context("set SPUD_TEST_MODEL")?);
    let mut pack = Pack::open(&path, false)?;
    let h = pack.ple_hash()?;
    // Independent integer fixtures from the published multiplicative XOR rule
    // with the UD manifest's moduli and offsets, first and third token.
    assert_eq!(
        addresses(h, [760, 248044, 248044]),
        [
            5400450, 11138969, 20352362, 32606316, 47297707, 55376920, 60532479, 79412883,
            80078243, 92417250, 108927314, 110928384, 124576503, 136425375, 142097157, 153104212
        ]
    );
    assert_eq!(
        addresses(h, [314, 6511, 760]),
        [
            1651553, 19979515, 27917276, 32348025, 47616723, 59365104, 64926246, 74425477,
            86065014, 90106938, 102815028, 117245417, 123303241, 131118151, 147937240, 151407871
        ]
    );
    for mut state in [State::default(), State::q8()] {
        let mut advance = |s: &mut State, ids: &[u32]| -> Result<Vec<f32>> {
            let mut trace = Vec::new();
            for (i, &id) in ids.iter().enumerate() {
                let logits = s.step(&mut pack, &mut Scalar, id, i + 1 == ids.len(), |_, v| {
                    trace.extend_from_slice(v);
                    Ok(())
                })?;
                trace.extend(logits);
            }
            Ok(trace)
        };
        advance(&mut state, &[760, 6511, 314])?;
        let checkpoint = state.clone();
        let expected = advance(&mut state, &[9338, 369])?;
        let mut branch = checkpoint.clone();
        advance(&mut branch, &[248044, 16, 10])?;
        branch = checkpoint;
        assert_eq!(advance(&mut branch, &[9338, 369])?, expected);
    }
    Ok(())
}
