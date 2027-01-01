//! Manual optimization has a stderr pipe. During automatic startup the
//! console can detach, and the server's telemetry pipe is not ready yet.
//! Keep one temporary snapshot, deleted by Windows even on cancellation.
use serde_json::Value;
use std::cell::RefCell;
use std::fs::File;
use std::io::{Seek, Write};
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_ATTRIBUTE_TEMPORARY, FILE_FLAG_DELETE_ON_CLOSE,
};

fn snapshot(path: &Path) -> std::io::Result<File> {
    File::options()
        .create_new(true)
        .write(true)
        .attributes(FILE_ATTRIBUTE_TEMPORARY)
        .custom_flags(FILE_FLAG_DELETE_ON_CLOSE)
        .open(path)
}

fn startup_snapshot() -> Option<File> {
    let id = super::super::api::console::pipe_id()?;
    let home = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("Spud/Desktop");
    snapshot(&home.join(format!("{id}.tune"))).ok()
}

fn publish(file: &mut File, event: &Value) -> std::io::Result<()> {
    file.rewind()?;
    let bytes = event.to_string();
    file.write_all(bytes.as_bytes())?;
    file.set_len(bytes.len() as u64)
}

pub(super) fn tune_progress(event: Value) {
    if std::env::var_os("SPUD_TUNE_PROGRESS").is_some() {
        eprintln!("@tune {event}");
    } else {
        thread_local! {
            static STARTUP: RefCell<Option<File>> = RefCell::new(startup_snapshot());
        }
        STARTUP.with_borrow_mut(|file| {
            if let Some(file) = file {
                // Progress display must never prevent an optimization.
                let _ = publish(file, &event);
            }
        });
    }
}

#[test]
fn snapshot_replaces_longer_events_and_disappears_on_close() -> std::io::Result<()> {
    let path = std::env::temp_dir().join(format!("spud-tune-{}.tmp", std::process::id()));
    let mut file = snapshot(&path)?;
    publish(
        &mut file,
        &serde_json::json!({"stage":"probe", "gpu_experts":1234}),
    )?;
    let next = serde_json::json!({"stage":"warmup"});
    publish(&mut file, &next)?;
    assert_eq!(std::fs::read_to_string(&path)?, next.to_string());
    drop(file);
    assert!(!path.exists());
    Ok(())
}
