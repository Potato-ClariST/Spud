use super::*;
#[test]
fn atomic_backup() -> Result<()> {
    let dir = env::temp_dir().join(format!("spud-save-{}", getrandom::u64()?));
    let file = dir.join("profile.json");
    let guard = lock(&dir, "test.lock")?;
    assert!(lock(&dir, "test.lock").is_err());
    save(&file, &json!(1))?;
    save(&file, &json!(2))?;
    assert_eq!(read(&file)?, 2);
    assert_eq!(read(&file.with_extension("json.bak"))?, 1);
    drop(guard);
    fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn comparison_worker_commands_parse_in_engine() -> Result<()> {
    spud_bench::check_variants(
        |cmd| {
            use clap::Parser;
            crate::Cli::try_parse_from(
                std::iter::once(std::ffi::OsStr::new("spud")).chain(cmd.get_args()),
            )?;
            Ok(())
        },
        cfg!(feature = "dflash-eval"),
    )
}
