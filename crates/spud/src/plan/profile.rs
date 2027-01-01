//! Per-user placement presets. The profile cannot supply arbitrary CLI flags.
use super::{DraftDepth, Limits, Model, Result};
use clap::ArgMatches;

#[derive(clap::Args)]
#[group(id = "PlacementProfile")]
pub struct Options {
    /// Named local tuning environment for this model and machine.
    #[arg(long, default_value = "default", value_parser = environment)]
    environment: String,
    /// Ignore saved placement defaults for this invocation.
    #[arg(long)]
    pub(crate) no_profile: bool,
}

pub(crate) fn environment(value: &str) -> Result<String, &'static str> {
    if (1..=48).contains(&value.len())
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        Ok(value.to_owned())
    } else {
        Err("use 1–48 ASCII letters, digits, underscores or hyphens")
    }
}

/// Bump when a kernel, planner or residency change makes an old measurement
/// misleading: different speeds between tiles or placements, or different
/// memory use at the same settings. UI, CLI, API and documentation changes
/// keep the epoch, so rebuilding Spud keeps saved profiles.
#[cfg(feature = "hip")]
pub(crate) const PROFILE_KERNEL_EPOCH: u32 = 4;
#[cfg(feature = "hip")]
pub(crate) const KIND: &str = "placement-v2";
/// Version 1 files stay where they are and are never read.
#[cfg(feature = "hip")]
pub(crate) const FOLDER: &str = "profiles/v2";

/// Draft mode a profile applies to. Each mode has its own profile key.
#[cfg(feature = "hip")]
pub(crate) fn speculation(mtp: bool, l: &Limits, depth: DraftDepth) -> &'static str {
    if depth.label() == "dflash2" {
        "dflash2"
    } else if l.no_mtp || !mtp {
        "off"
    } else if l.ngram {
        "mtp-2+ngram"
    } else {
        "mtp-2"
    }
}

/// DFlash2 is already active through its checkpoint size.
#[cfg(feature = "hip")]
pub(super) fn activate(mode: &str, l: &mut Limits, depth: &mut DraftDepth) {
    depth.two = mode.starts_with("mtp-2");
    l.ngram = mode == "mtp-2+ngram";
}

#[derive(Default)]
pub struct State {
    #[cfg(feature = "hip")]
    pub(crate) hardware: Option<serde_json::Value>,
    pub(super) tuning: Option<serde_json::Value>,
    // Transient snapshot used to price the candidate panel. The final
    // placement gets fresh readings and the persisted settings stay unchanged.
    #[cfg(feature = "hip")]
    pub(super) tuning_budget: Option<super::Budgets>,
    /// Counts the unlocked trial search may load, lowest and highest.
    pub(crate) expert_range: Option<[u64; 2]>,
    #[cfg(feature = "hip")]
    pub(crate) dflash_digest: Option<String>,
    pub(crate) key: Option<String>,
    pub(crate) status: &'static str,
    /// Switches of an active profile or of the planner defaults.
    #[cfg(feature = "hip")]
    pub(crate) serving: super::automatic::Serving,
    // Keep separate from the CLI count so only a saved count may be dropped.
    pub(super) experts: Option<u32>,
    /// A profile or the planner chose the prompt loan, so it may go when RAM
    /// is short. Trials keep the loan they measure.
    pub(crate) automatic_loan: bool,
}

impl State {
    pub fn active(&self) -> bool {
        matches!(self.status, "applied" | "overridden" | "tuning" | "default")
    }

    /// The settings come from a file written after a full measurement.
    #[cfg(feature = "hip")]
    pub(crate) fn measured(&self, experts: usize) -> bool {
        self.status == "applied" && self.experts == Some(experts as u32)
    }

    #[cfg(feature = "matrix-trial")]
    pub(crate) fn measured_experts(&self) -> Option<u32> {
        self.experts.filter(|&n| self.measured(n as usize))
    }

    /// The planner chose the settings, without a measurement.
    #[cfg(feature = "hip")]
    pub(crate) fn planned(&self) -> bool {
        self.status == "default"
    }

    #[cfg(all(test, feature = "hip"))]
    pub(crate) fn set_status(&mut self, status: &'static str) {
        self.status = status;
    }
}

#[cfg(not(feature = "hip"))]
impl Options {
    pub fn resolve(
        &self,
        _: &Model,
        _: &mut Limits,
        _: &mut DraftDepth,
        _: &ArgMatches,
    ) -> Result<()> {
        Ok(())
    }
}

#[cfg(feature = "hip")]
pub(crate) use live::DirectSettings;
#[cfg(feature = "hip")]
mod live {
    use super::*;
    use crate::plan::{COUNT, CpuActivations, KvValue, automatic, mib};
    use anyhow::ensure;
    use clap::parser::ValueSource;
    use serde::Deserialize;
    use sha2::{Digest, Sha256};
    use std::{
        env, fs,
        io::{ErrorKind, Read},
        path::PathBuf,
    };

    mod direct;
    mod startup;
    pub(crate) use direct::DirectSettings;

    #[derive(Deserialize)]
    struct Profile {
        schema: u32,
        kind: String,
        speculation: String,
        environment: String,
        profile_key: String,
        settings: Settings,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Settings {
        #[serde(default = "default_depth")]
        ple_queue_depth: u32,
        ctx: u64,
        prefill_chunk: u64,
        threads: u64,
        gpu_experts: u32,
        gpu_mib: Option<u64>,
        host_headroom_mib: u64,
        kv_v: KvValue,
        // The planner gives these up when memory is short. Early v2 files do
        // not say whether it did, so they count as invalid.
        prefetch_experts: bool,
        map_embedding: bool,
        // Files without these were measured with all of them off.
        prefill_loan: bool,
        window_cache: bool,
        replay_delta: bool,
        gpu_sampling: bool,
        decode_promote: bool,
    }

    fn default_depth() -> u32 {
        16
    }

    fn parse(data: &[u8], name: &str, mode: &str, key: &str) -> Result<Settings> {
        let p: Profile = serde_json::from_slice(data)?;
        ensure!(
            p.schema == 2
                && p.kind == KIND
                && p.speculation == mode
                && p.profile_key == key
                && p.environment == name,
            "profile identity mismatch"
        );
        let s = p.settings;
        ensure!(
            (128..=1048576).contains(&s.ctx)
                && (128..=8192).contains(&s.prefill_chunk)
                && (1..=1024).contains(&s.threads)
                && (1..=64).contains(&s.ple_queue_depth)
                && s.gpu_experts <= COUNT as u32
                && s.gpu_mib != Some(0),
            "invalid placement settings"
        );
        mib(s.host_headroom_mib)?;
        if let Some(cap) = s.gpu_mib {
            mib(cap)?;
        }
        Ok(s)
    }

    /// Everything a measurement depends on.
    struct Subject<'a> {
        environment: &'a str,
        mode: &'a str,
        /// Covers all tensor hashes and the PLE payload, inside a pack or
        /// next to a direct GGUF. Model checked it on the open file handle.
        manifest: [u8; 32],
        dflash: Option<&'a str>,
        hardware: &'a serde_json::Value,
    }

    fn fingerprint(s: &Subject<'_>, version: &str, epoch: u32) -> Result<String> {
        let mut hash = Sha256::new();
        hash.update(b"spud/placement-v2");
        hash.update(s.manifest);
        hash.update(serde_json::to_vec(&(
            (version, epoch),
            (s.environment, s.mode, s.dflash),
            env::consts::OS,
            env::consts::ARCH,
            env::var("COMPUTERNAME").ok(),
            env::var("PROCESSOR_IDENTIFIER").ok(),
            s.hardware,
        ))?);
        Ok(hex::encode(hash.finalize()))
    }

    fn placement_key(s: &Subject<'_>) -> Result<String> {
        fingerprint(s, env!("CARGO_PKG_VERSION"), PROFILE_KERNEL_EPOCH)
    }

    fn read_bytes(key: &str) -> Result<Option<Vec<u8>>> {
        let Some(root) = env::var_os("LOCALAPPDATA") else {
            return Ok(None);
        };
        let path = PathBuf::from(root)
            .join("Spud")
            .join(FOLDER)
            .join(format!("{key}.json"));
        let f = match fs::File::open(path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            file => file?,
        };
        let mut bytes = Vec::new();
        f.take(1024 * 1024 + 1).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= 1024 * 1024, "profile too large");
        Ok(Some(bytes))
    }
    fn read(name: &str, mode: &str, key: &str) -> Result<Option<Settings>> {
        read_bytes(key)?
            .map(|b| parse(&b, name, mode, key))
            .transpose()
    }

    impl Options {
        pub fn resolve(
            &self,
            pack: &Model,
            limits: &mut Limits,
            depth: &mut DraftDepth,
            supplied: &ArgMatches,
        ) -> Result<()> {
            limits.profile.tuning = None;
            limits.profile.tuning_budget = None;
            limits.profile.expert_range = None;
            let hardware = crate::hardware::identity(&crate::hip::readings()?, Some(pack))?;
            let mode = speculation(pack.inventory.features.mtp, limits, *depth);
            let key = placement_key(&Subject {
                environment: &self.environment,
                mode,
                manifest: pack.directory_digest,
                dflash: limits.profile.dflash_digest.as_deref(),
                hardware: &hardware,
            })?;
            limits.profile.hardware = Some(hardware);
            let status = self.select(limits, depth, mode, supplied, || {
                read(&self.environment, mode, &key)
            });
            limits.profile.key = Some(key);
            limits.profile.status = status;
            Ok(())
        }

        fn select(
            &self,
            limits: &mut Limits,
            depth: &mut DraftDepth,
            mode: &str,
            supplied: &ArgMatches,
            load: impl FnOnce() -> Result<Option<Settings>>,
        ) -> &'static str {
            let locks = limits.locks;
            let explicit = |arg| {
                locks.contains(arg) || supplied.value_source(arg) == Some(ValueSource::CommandLine)
            };
            limits.kernels.gpu_defaults();
            if self.no_profile {
                return "disabled";
            }
            // Kernel and depth combinations are explicit execution modes.
            if limits.manual_kernels(*depth, supplied) {
                return "manual";
            }
            // A saved profile could change the requested KV format. Plan a
            // fresh GPU placement without launching a tuning sweep.
            if explicit("kv_k") || explicit("kv_v") {
                return "precision";
            }
            let s = match load() {
                Ok(Some(s)) => s,
                Ok(None) => return "missing",
                Err(e) => {
                    eprintln!("Ignoring invalid placement profile: {e}");
                    return "invalid";
                }
            };
            if !explicit("ctx") {
                limits.ctx = s.ctx;
            }
            if !explicit("prefill_chunk") {
                limits.prefill_chunk = s.prefill_chunk;
            }
            if !explicit("host_headroom_mib") {
                limits.host_headroom_mib = s.host_headroom_mib;
            }
            if !explicit("cpu_activations") {
                limits.cpu_activations = CpuActivations::Q8K;
            }
            limits.threads.get_or_insert(s.threads);
            if !explicit("ple_queue_depth") {
                limits.ple_queue_depth = s.ple_queue_depth;
            }
            limits.gpu_mib = limits.gpu_mib.or(s.gpu_mib);
            limits.kv_k = s.kv_v.key().into();
            limits.profile.automatic_loan = !explicit("prefill_loan");
            let explicit_loan = limits.kernels.prefill_loan;
            limits.kernels = automatic::streamed(s.kv_v, limits.exact_scores, limits.kernels);
            // Another context or tile can leave no room for a measured loan.
            limits.kernels.prefill_loan = if limits.profile.automatic_loan {
                s.prefill_loan && crate::plan::tune::default_loan(mode, limits)
            } else {
                explicit_loan
            };
            limits.profile.serving = automatic::Serving {
                window_cache: s.window_cache,
                replay_delta: s.replay_delta,
                gpu_sampling: s.gpu_sampling,
                decode_promote: s.decode_promote,
            };
            limits.kernels.prefetch_experts = s.prefetch_experts || explicit("prefetch_experts");
            limits.map_embedding = s.map_embedding || explicit("map_embedding");
            activate(mode, limits, depth);
            if limits.gpu_experts.is_some() {
                "overridden"
            } else {
                limits.profile.experts = Some(s.gpu_experts);
                "applied"
            }
        }
    }

    #[cfg(test)]
    mod tests;
}
