//! First-start placement. The controller owns no model allocation while
//! the optimizer runs its short-lived, explicitly unprofiled servers.
use super::*;
use anyhow::Context;
use std::fs::{File, TryLockError};

pub(super) fn eligible(status: &str, supplied: &ArgMatches) -> bool {
    matches!(status, "missing" | "invalid")
        && ![
            "ctx",
            "gpu_experts",
            "auto_gpu_experts",
            "gpu_mib",
            "host_mib",
            "host_headroom_mib",
            "mapped_mib",
            "threads",
            "ple_queue_depth",
            "prefill_chunk",
            "prefill_loan",
            "cpu_activations",
        ]
        .iter()
        .any(|name| supplied.value_source(name) == Some(ValueSource::CommandLine))
}

fn acquire(path: &std::path::Path) -> Result<File> {
    let file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(TryLockError::WouldBlock) => {
            anyhow::bail!("another Spud startup is tuning the GPU. Retry after it finishes")
        }
        Err(TryLockError::Error(e)) => Err(e).context("locking the Spud tuning directory"),
    }
}

impl Options {
    pub fn tune_missing(
        &self,
        pack: &Model,
        limits: &mut Limits,
        depth: &mut DraftDepth,
        supplied: &ArgMatches,
        draft: Option<&std::path::Path>,
    ) -> Result<()> {
        if ["threads", "prefill_chunk", "gpu_experts", "ple_queue_depth"]
            .iter()
            .any(|key| limits.locks.contains(key))
            || !eligible(limits.profile.status, supplied)
        {
            return Ok(());
        }
        let Some(root) = env::var_os("LOCALAPPDATA") else {
            eprintln!("Automatic tuning needs LOCALAPPDATA. Using planner defaults.");
            return Ok(());
        };
        let dir = PathBuf::from(root).join("Spud").join(FOLDER);
        fs::create_dir_all(&dir)?;
        let _lock = acquire(&dir.join("tuning.lock"))?;
        // A different startup may have completed between resolution and locking.
        let resolve = |l: &mut Limits, d: &mut DraftDepth| {
            if pack.spec.is_qwen4() {
                self.resolve(pack, l, d, supplied)
            } else {
                self.resolve_direct(pack, l, supplied, draft)
            }
        };
        resolve(limits, depth)?;
        if limits.profile.active() {
            return Ok(());
        }
        let expected = limits
            .profile
            .key
            .as_deref()
            .context("missing profile key")?;
        eprintln!(
            "No matching placement for this model and machine. Tuning at 256K Q8/Q8 before serving."
        );
        match crate::native::optimize::automatic(
            limits,
            draft,
            &self.environment,
            expected,
            supplied,
        ) {
            Ok(true) => {}
            Ok(false) => {
                eprintln!("Nothing to compare on this machine. Using guarded planner defaults.");
                return Ok(());
            }
            Err(error) => {
                eprintln!("Automatic tuning failed ({error:#}). Using guarded planner defaults.");
                return Ok(());
            }
        }
        resolve(limits, depth)?;
        ensure!(
            limits.profile.active(),
            "optimizer did not publish a matching placement"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn tuning_lock_is_exclusive_and_reusable() -> Result<()> {
        let path = env::temp_dir().join(format!("spud-tuning-{}.lock", std::process::id()));
        let first = acquire(&path)?;
        assert!(
            acquire(&path)
                .unwrap_err()
                .to_string()
                .contains("another Spud")
        );
        drop(first);
        drop(acquire(&path)?);
        fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn disabling_the_draft_conflicts_with_every_depth() {
        for depth in ["--mtp-1", "--mtp-2", "--mtp-5"] {
            let args = ["spud", "plan", "--model", "x", "--device-routing"];
            let parse = |extra: &[&str]| {
                crate::Cli::command().try_get_matches_from(args.iter().chain(extra))
            };
            let kind = parse(&["--no-mtp", depth]).unwrap_err().kind();
            assert_eq!(kind, clap::error::ErrorKind::ArgumentConflict);
        }
    }

    #[test]
    fn automatic_tuning_requires_an_unconfigured_start() {
        let matches = |extra: &[&str]| {
            let mut cli = crate::Cli::command()
                .try_get_matches_from(["spud", "serve", "--model", "x"].iter().chain(extra))
                .unwrap();
            cli.remove_subcommand().unwrap().1
        };
        let bare = matches(&["--port", "0", "--environment", "work", "--trust-verified"]);
        assert!(eligible("missing", &bare));
        assert!(eligible("invalid", &bare));
        for status in ["applied", "disabled", "manual", "overridden"] {
            assert!(!eligible(status, &bare));
        }
        for (name, value) in [
            ("--ctx", "262144"),
            ("--gpu-experts", "0"),
            ("--auto-gpu-experts", "2700"),
            ("--gpu-mib", "12000"),
            ("--host-mib", "20000"),
            ("--host-headroom-mib", "2048"),
            ("--mapped-mib", "0"),
            ("--threads", "8"),
            ("--prefill-chunk", "512"),
            ("--cpu-activations", "fp32"),
        ] {
            assert!(!eligible("missing", &matches(&[name, value])));
        }
        for loan in ["--prefill-loan", "--prefill-loan=false"] {
            assert!(!eligible("missing", &matches(&[loan])));
        }
    }
}
