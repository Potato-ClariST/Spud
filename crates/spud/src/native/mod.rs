//! Native controllers run isolated trials with the current executable.
use crate::resident::serve::bench::WORKLOAD;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};
mod calibration;
pub mod chat;
pub mod menu;
pub mod optimize;
pub(crate) use spud_control::probes;
fn engine() -> Result<PathBuf> {
    Ok(env::current_exe()?)
}
use spud_control::{MIB, number, output, positive, prompts, stream};
fn cli(action: &str) -> Result<Command> {
    spud_control::cli(engine()?, action)
}
/// The other parts of a sharded GGUF that exist next to `model`. The names
/// follow `NAME-00001-of-00002.gguf`.
fn shards(model: &Path) -> Vec<PathBuf> {
    let parts = || {
        let (head, count) = model.file_stem()?.to_str()?.rsplit_once("-of-")?;
        let (name, index) = head.rsplit_once('-')?;
        index.parse::<u32>().ok()?;
        let total: u32 = count.parse().ok().filter(|n| *n <= 1000)?;
        let width = index.len();
        Some(
            (1..=total)
                .map(|i| model.with_file_name(format!("{name}-{i:0width$}-of-{count}.gguf")))
                .filter(|p| p != model && p.is_file())
                .collect(),
        )
    };
    model
        .extension()
        .filter(|e| *e == "gguf")
        .and_then(|_| parts())
        .unwrap_or_default()
}

#[test]
fn identity_covers_every_shard() -> Result<()> {
    let dir = env::temp_dir().join(format!("spud-shards-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let part = |i| dir.join(format!("m-0000{i}-of-00003.gguf"));
    for i in 1..=3 {
        fs::write(part(i), [i])?;
    }
    assert_eq!(shards(&part(1)), [part(2), part(3)]);
    let before = identity(&part(1), None, None)?;
    fs::write(part(3), "changed")?;
    assert_ne!(before, identity(&part(1), None, None)?);
    assert!(shards(&dir.join("m.gguf")).is_empty());
    assert!(shards(&dir.join("m.spud")).is_empty());
    fs::remove_dir_all(dir)?;
    Ok(())
}

/// Every file a trial reads, plus this executable.
fn identity(model: &Path, ple: Option<&Path>, draft: Option<&Path>) -> Result<Value> {
    let sidecar = ple.map_or_else(|| model.with_extension("spudple"), Path::to_owned);
    let mut files = vec![engine()?, model.to_owned()];
    files.extend(shards(model));
    if ple.is_some() || sidecar.is_file() {
        files.push(sidecar);
    }
    match draft {
        Some(dir) if dir.is_dir() => {
            files.extend(["config.json", "model.safetensors"].map(|f| dir.join(f)));
        }
        Some(file) => files.push(file.to_owned()),
        None => {}
    }
    spud_control::identity(&files)
}

fn directory(name: &str) -> Result<PathBuf> {
    Ok(
        PathBuf::from(env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is unset")?)
            .join("Spud")
            .join(name),
    )
}
fn lock(dir: &Path, name: &str) -> Result<File> {
    fs::create_dir_all(dir)?;
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(name))?;
    file.try_lock().context("another Spud setup is running")?;
    Ok(file)
}
fn read(path: &Path) -> Result<Value> {
    ensure!(
        fs::metadata(path)?.len() <= 1024 * 1024,
        "profile too large"
    );
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
fn save(path: &Path, data: &Value) -> Result<()> {
    let dir = path.parent().context("missing profile folder")?;
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".spud-{:016x}.tmp", getrandom::u64()?));
    fs::create_dir(&tmp)?;
    let result = (|| {
        let pending = tmp.join("new");
        fs::write(&pending, serde_json::to_vec_pretty(data)?)?;
        if path.exists() {
            let prior = tmp.join("prior");
            fs::copy(path, &prior)?;
            fs::rename(prior, path.with_extension("json.bak"))?;
        }
        fs::rename(pending, path)?;
        Ok(())
    })();
    let _ = fs::remove_dir_all(tmp);
    result
}
#[cfg(test)]
mod tests;
