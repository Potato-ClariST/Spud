use super::*;
#[test]
fn explicit_flags_win_even_when_equal_to_defaults() -> Result<()> {
    use clap::CommandFactory;
    let locks =
        Locks::parse(br#"{"threads":4,"ple_queue_depth":2,"gpu_experts":0,"prefill_chunk":8192}"#)?;
    for action in ["plan", "serve", "bench", "optimize"] {
        let mut args = vec!["spud", action, "--model", "x", "--ple-queue-depth", "16"];
        if action == "bench" {
            args.extend(["--suite", "tune"]);
        }
        let m = crate::Cli::command().try_get_matches_from(args)?;
        let effective = locks.without_cli(m.subcommand().unwrap().1);
        assert_eq!(effective.threads, Some(4));
        assert_eq!(effective.gpu_experts, Some(0));
        assert_eq!(effective.ple_queue_depth, None);
        assert!(effective.contains("prefill_chunk"));
    }
    Ok(())
}
#[test]
fn locked_tile_pins_automatic_prefill() -> Result<()> {
    use clap::CommandFactory;
    let m = crate::Cli::command().try_get_matches_from([
        "spud",
        "serve",
        "--model",
        "x",
        "--stream-experts",
        "--auto-gpu-experts",
        "2850",
        "--auto-prefill",
    ])?;
    assert!(
        Locks::parse(br#"{"prefill_chunk":8192}"#)?
            .without_cli(m.subcommand().unwrap().1)
            .contains("prefill_chunk")
    );
    Ok(())
}
#[test]
fn unscoped_commands_and_automatic_defaults_do_not_pin() -> Result<()> {
    let empty = clap::Command::new("resident").try_get_matches_from(["resident"])?;
    assert!(Locks::for_matches(&empty)?.is_none());
    let parser = clap::Command::new("test").arg(
        clap::Arg::new("auto_gpu_experts")
            .long("auto-gpu-experts")
            .value_parser(clap::value_parser!(u32))
            .default_value("100"),
    );
    for (args, locked) in [
        (vec!["test"], true),
        (vec!["test", "--auto-gpu-experts", "100"], false),
    ] {
        let m = parser.clone().try_get_matches_from(args)?;
        assert_eq!(
            Locks {
                gpu_experts: Some(10),
                ..Default::default()
            }
            .without_cli(&m)
            .gpu_experts
            .is_some(),
            locked
        );
    }
    Ok(())
}
#[test]
fn invalid_locks_fail_closed() {
    for s in [
        r#"{"threads":0}"#,
        r#"{"ctx":128}"#,
        r#"{"gpu_experts":268435457}"#,
        r#"{"ple_queue_depth":65}"#,
        r#"{"threads":2,"threads":3}"#,
    ] {
        assert!(Locks::parse(s.as_bytes()).is_err());
    }
}
