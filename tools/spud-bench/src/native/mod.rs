use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

pub mod compare;
pub mod report;
mod workload;
use spud_control::probes;
use spud_control::{MIB, median, number, output, positive, prompts, stream};
use spud_format::staging;
fn cli(action: &str) -> Result<Command> {
    spud_control::cli(engine()?, action)
}
fn identity(model: &Path) -> Result<Value> {
    spud_control::identity(&[engine()?, model.to_owned(), model.with_extension("spudple")])
}
fn engine() -> Result<PathBuf> {
    Ok(env::current_exe()?.with_file_name("spud.exe"))
}
// The HIP engine's tests also parse the complete command against its real
// CLI. Standalone controller tests require no installed sibling executable.
#[cfg(test)]
fn validate_worker(c: &Command) -> Result<()> {
    let mut args = c.get_args();
    ensure!(matches!(
        args.next().and_then(|s| s.to_str()),
        Some("serve" | "resident")
    ));
    ensure!(args.any(|s| s == "--model"));
    Ok(())
}
