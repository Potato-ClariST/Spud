use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{env, fs, path::PathBuf, process::Command};

struct Sandbox(PathBuf);
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn sandbox() -> Result<Sandbox> {
    let dir = env::temp_dir().join(format!("Spud native test {:016x}", getrandom::u64()?));
    fs::create_dir(&dir)?;
    Ok(Sandbox(dir))
}
fn spud(dir: &Sandbox) -> Result<Command> {
    let mut c = Command::new(env!("CARGO_BIN_EXE_spud-bench"));
    let paths = env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .filter(|p| !p.join("python.exe").is_file() && !p.join("py.exe").is_file())
        .collect::<Vec<_>>();
    c.env("PATH", env::join_paths(paths)?)
        .env("LOCALAPPDATA", &dir.0)
        .env_remove("SPUD_API_KEY");
    Ok(c)
}
#[test]
fn suites_without_interpreter() -> Result<()> {
    let d = sandbox()?;
    for suite in [
        "mtp",
        "refresh",
        "projection",
        "depth",
        "placement",
        "thinking",
        "xl",
        "browser",
        "vocab",
        "phase-c",
        "dflash",
        "history",
    ] {
        let out = spud(&d)?
            .args([
                "compare",
                "--suite",
                suite,
                "--model",
                "unused.spud",
                "--dry-run",
            ])
            .output()?;
        ensure!(out.status.success(), "{suite} failed");
        let v: Value = serde_json::from_slice(&out.stdout)?;
        ensure!(!v["cases"].as_array().unwrap().is_empty(), "empty panel");
    }
    assert!(!d.0.join("Spud").exists());
    Ok(())
}
#[test]
fn compare_report_rejects_interrupted_runs() -> Result<()> {
    let d = sandbox()?;
    let file = d.0.join("partial.jsonl");
    let row = json!({"expected_trials":2, "case":"first", "mode":"plain","run":0,
        "input_hash":"a".repeat(64),"output_hash":"b".repeat(64),"binary":"c".repeat(64),
        "generated":12,"ttft_s":0.5,"total_s":1.0});
    let report = || -> Result<_> { Ok(spud(&d)?.args(["report", "compare"]).arg(&file).output()?) };
    fs::write(&file, format!("{row}\n"))?;
    let partial = report()?;
    assert!(!partial.status.success());
    assert!(String::from_utf8_lossy(&partial.stderr).contains("incomplete comparison"));
    let mut other = row.clone();
    other["mode"] = "mtp2".into();
    fs::write(&file, format!("{row}\n{other}\n"))?;
    let complete = report()?;
    ensure!(
        complete.status.success(),
        "{}",
        String::from_utf8_lossy(&complete.stderr)
    );
    let summary: Value = serde_json::from_slice(&complete.stdout)?;
    assert_eq!(summary["variants"]["mtp2"]["decode_tps"], 22.0);
    Ok(())
}
