#[test]
fn invalid_main_precedes_missing_companion() {
    let path = std::env::temp_dir().join(format!("spud-invalid-{}.spud", std::process::id()));
    let mut file = std::fs::File::create_new(&path).unwrap();
    std::io::Write::write_all(&mut file, &[0; 4096]).unwrap();
    drop(file);
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_spud-pack"))
        .args(["verify", "--model"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("magic"));
}
