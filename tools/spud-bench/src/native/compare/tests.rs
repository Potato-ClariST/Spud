use super::*;
use clap::Parser;

#[test]
fn earlier_control_and_candidate_use_exact_scores() -> Result<()> {
    let cli = crate::Cli::try_parse_from([
        "spud",
        "compare",
        "--suite",
        "mtp",
        "--model",
        "unused",
        "--control",
        "old.exe",
    ])?;
    let crate::Command::Compare(o) = cli.command else {
        unreachable!()
    };
    for mode in o.variants()? {
        let (cmd, _, _) = resident::configuration(&o, &mode)?;
        assert!(!cmd.get_args().any(|a| a == "--wmma-scores"), "{mode}");
        assert_eq!(
            cmd.get_args().any(|a| a == "--exact-scores"),
            mode == "candidate"
        );
    }
    Ok(())
}

#[test]
fn verifies_configured_and_active_depth() {
    let mut m = json!({"configured_depth":"mtp-2+ngram-5", "speculation":"mtp-2+ngram-5"});
    assert!(check_mode("mixed5", &m, false).is_ok());
    assert!(check_mode("combined5", &m, false).is_err());
    m["speculation"] = "off".into();
    assert!(check_mode("mixed5", &m, false).is_err());
    assert!(check_mode("mixed5", &m, true).is_ok());
}

#[test]
fn every_variant_builds_a_valid_worker_command() -> Result<()> {
    check_variants(
        crate::native::validate_worker,
        cfg!(feature = "dflash-eval"),
    )
}
