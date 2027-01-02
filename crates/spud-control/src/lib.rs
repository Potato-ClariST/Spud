//! Shared controller utilities. Callers supply the executable to launch.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    fs::File,
    path::PathBuf,
    process::{Command, Stdio},
    time::{Duration, Instant},
};
pub mod probes;
pub mod prompts;
pub mod stream;
use probes::balanced_high;
pub const MIB: u64 = 1 << 20;
pub fn cli(engine: PathBuf, action: &str) -> Result<Command> {
    let mut c = Command::new(engine);
    c.arg(action)
        .env_remove("SPUD_API_KEY")
        .env("SPUD_NO_UPDATE_CHECK", "1");
    Ok(c)
}
pub fn output(c: &mut Command) -> Result<Value> {
    let out = c.output()?;
    ensure!(
        out.status.success(),
        "Spud trial failed. {}",
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .join(" ")
    );
    Ok(serde_json::from_slice(&out.stdout)?)
}
/// Like `output`, but let the child write its progress to our stderr.
pub fn report(c: &mut Command) -> Result<Value> {
    let out = c.stderr(Stdio::inherit()).output()?;
    let report = serde_json::from_slice::<Value>(&out.stdout);
    ensure!(
        out.status.success(),
        "Spud trial failed. {}",
        report
            .ok()
            .and_then(|r| r["error"].as_str().map(str::to_owned))
            .unwrap_or_else(|| "See the messages above.".into())
    );
    Ok(report?)
}
pub fn number(v: &Value, k: &str) -> Result<u64> {
    v[k].as_u64().with_context(|| format!("invalid {k}"))
}
pub fn positive(v: &Value, k: &str) -> Result<f64> {
    v[k].as_f64()
        .filter(|x| x.is_finite() && *x > 0.)
        .with_context(|| format!("invalid {k}"))
}
pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.
}
pub fn identity(paths: &[PathBuf]) -> Result<Value> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };
    let mut files = vec![];
    for p in paths {
        let f = File::open(p).with_context(|| format!("opening {}", p.display()))?;
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        // The file stays open and the output struct is writable throughout the call.
        if unsafe { GetFileInformationByHandle(f.as_raw_handle(), &mut info) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // Raw FILETIME parts, so a zeroed or pre-1970 date is still valid.
        files.push(json!([
            info.nFileSizeHigh,
            info.nFileSizeLow,
            info.ftLastWriteTime.dwHighDateTime,
            info.ftLastWriteTime.dwLowDateTime,
            info.dwVolumeSerialNumber,
            info.nFileIndexHigh,
            info.nFileIndexLow
        ]));
    }
    Ok(json!(files))
}
