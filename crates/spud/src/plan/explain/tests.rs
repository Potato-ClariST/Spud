use super::*;
use crate::{Cli, Command};
use clap::Parser;
use spud_format::layout::{Encoding, Layout};

#[test]
fn nano_companion_shares_the_native_inventory_check() {
    let plain = direct_coverage(&Ok(()), false);
    assert_eq!(plain["decoder"]["status"], "passed");
    assert_eq!(plain["mtp"]["status"], "not_selected");
    let combined = direct_coverage(&Ok(()), true);
    assert_eq!(combined["mtp"]["kind"], "companion");
    assert_eq!(combined["mtp"]["status"], "passed");
    let failed = direct_coverage(&Err(anyhow::anyhow!("unsupported expert")), true);
    assert_eq!(failed["decoder"]["status"], "failed");
    assert_eq!(failed["decoder"]["reason"], "unsupported expert");
    assert_eq!(failed["mtp"]["status"], "not_confirmed");
}

#[test]
fn explain_is_opt_in_and_open_failure_is_not_a_capacity_verdict() -> Result<()> {
    for flags in [
        &[][..],
        &["--explain"],
        &["--json", "--explain", "--audit-memory"],
    ] {
        let cmd = Cli::try_parse_from(["spud", "plan", "--model", "x"].iter().chain(flags))?;
        let Command::Plan(args) = cmd.command else {
            unreachable!()
        };
        assert_eq!(args.explain, flags.contains(&"--explain"));
        if !args.explain {
            continue;
        }
        let mut report = Value::Null;
        let error = anyhow::anyhow!("invalid Spud pack magic");
        assert!(attach(&mut report, None, &args, Err(error)).is_err());
        assert!(report["fits"].is_null());
        let x = &report["explanation"];
        assert_eq!(x["pack"]["status"], "failed");
        assert_eq!(x["preflight"]["reason"], "invalid Spud pack magic");
        assert_eq!(x["kernels"]["status"], "not_checked");
        assert_eq!(x["capacity"]["status"], "not_checked");
        assert_eq!(x["payload"], "not_verified");
    }
    Ok(())
}

#[test]
fn check_only_selected_draft_and_reject_unsupported_triple() {
    let mut tensors = Vec::new();
    for id in 0..40 {
        for part in ["gate", "up", "down"] {
            let (encoding, dims) = if part == "down" {
                (Encoding::Q4_K, vec![512, 2048, 256])
            } else {
                (Encoding::IQ4_XS, vec![2048, 512, 256])
            };
            tensors.push(Tensor {
                name: format!("blk.{id}.ffn_{part}_exps.weight"),
                role: Role::Expert,
                encoding,
                stored_bytes: encoding.bytes(&dims).unwrap(),
                dims,
                layout: Layout::BlockLe,
                offset: 0,
                source: 0,
                sha256: String::new(),
            });
        }
    }
    let k = Kernels::default();
    let (checks, result) = kernels(&tensors, k, false);
    assert!(result.is_ok());
    assert_eq!(checks["mtp"]["status"], "not_selected");
    let (checks, result) = kernels(&tensors, k, true);
    assert!(result.is_err());
    assert_eq!(checks["decoder"]["status"], "passed");
    assert_eq!(checks["mtp"]["status"], "failed");
    // Gate and up may differ, but both need one of the universal encodings.
    for (encoding, valid) in [
        (Encoding::IQ1_M, true),
        (Encoding::TQ1_0, cfg!(feature = "matrix-trial")),
    ] {
        tensors[0].encoding = encoding;
        tensors[0].stored_bytes = encoding.bytes(&tensors[0].dims).unwrap();
        let rdna4 = Kernels { rdna4: true, ..k };
        assert_eq!(kernels(&tensors, rdna4, false).1.is_ok(), valid);
        assert!(kernels(&tensors, k, false).1.is_err());
    }
    let (checks, result) = kernels(&tensors, k, false);
    assert!(result.is_err());
    assert_eq!(checks["decoder"]["status"], "failed");
}
