use super::*;

#[test]
fn publication_reports_exact_rollback_paths() {
    let main = Temporary(PathBuf::from("model.partial"), false);
    let side = Temporary(PathBuf::from("side.partial"), false);
    let mut calls = 0;
    let error = publish_with(
        &main,
        &side,
        Path::new("model.spud"),
        Path::new("actual.spudple"),
        |_, _| {
            calls += 1;
            if calls == 1 {
                Ok(())
            } else {
                Err(io::Error::other("busy"))
            }
        },
    )
    .unwrap_err();
    assert_eq!(calls, 3);
    let text = format!("{error:#}");
    assert!(
        text.contains("actual.spudple")
            && text.contains("model.partial")
            && !text.contains("side.partial")
    );
}

#[test]
#[cfg(windows)]
fn extended_paths_and_sharing_retry() -> Result<()> {
    let path = PathBuf::from("x".repeat(270));
    let name = wide(&path)?;
    assert!(String::from_utf16_lossy(&name).starts_with(r"\\?\"));
    let device = wide(Path::new(r"\\.\C:\temp\pack"))?;
    assert_eq!(
        String::from_utf16(&device[..device.len() - 1])?,
        r"\\.\C:\temp\pack"
    );
    let mut n = 0;
    retry_sharing(|| {
        n += 1;
        if n < 3 {
            Err(io::Error::from_raw_os_error(31 + n))
        } else {
            Ok(())
        }
    })?;
    assert_eq!(n, 3);
    assert!(retry_sharing(|| Err(io::Error::from_raw_os_error(80))).is_err());
    Ok(())
}

#[test]
fn publish_never_clobbers_and_recovers_both_parts() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "spud-publish-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&root)?;
    let output = root.join("model.spud");
    let side = output.with_extension("spudple");
    let (main_tmp, mut a) = Temporary::create(&output)?;
    let (side_tmp, mut b) = Temporary::create(&side)?;
    a.write_all(b"main")?;
    b.write_all(b"side")?;
    drop((a, b));
    fs::write(&output, b"existing")?;
    assert!(publish(&main_tmp, &side_tmp, &output, &side).is_err());
    assert_eq!(fs::read(&output)?, b"existing");
    assert!(!side.exists());
    assert_eq!(fs::read(&main_tmp.0)?, b"main");
    assert_eq!(fs::read(&side_tmp.0)?, b"side");
    fs::remove_file(&output)?;
    fs::write(&side, b"existing")?;
    assert!(publish(&main_tmp, &side_tmp, &output, &side).is_err());
    assert_eq!(fs::read(&side)?, b"existing");
    fs::remove_file(&side)?;
    publish(&main_tmp, &side_tmp, &output, &side)?;
    assert_eq!(fs::read(&output)?, b"main");
    assert_eq!(fs::read(&side)?, b"side");
    fs::remove_file(output)?;
    fs::remove_file(side)?;
    fs::remove_dir(root)?;
    Ok(())
}
