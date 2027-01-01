//! Apply validated user locks between explicit CLI settings and learned profiles.
use anyhow::{Context, Result, ensure};
use clap::{ArgMatches, parser::ValueSource};
use serde::Deserialize;
use std::{
    fs::File,
    io::{ErrorKind, Read},
    path::PathBuf,
};

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Locks {
    pub threads: Option<u64>,
    pub prefill_chunk: Option<u64>,
    pub gpu_experts: Option<u32>,
    pub ple_queue_depth: Option<u32>,
}

impl Locks {
    fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() <= 4096, "lock file exceeds 4096 bytes");
        let l: Self = serde_json::from_slice(bytes)?;
        ensure!(
            l.threads.is_none_or(|n| (1..=1024).contains(&n)),
            "threads outside 1..1024"
        );
        ensure!(
            l.prefill_chunk
                .is_none_or(|n| (128..=super::MAX_TILE).contains(&n)),
            "invalid prefill_chunk"
        );
        ensure!(
            l.gpu_experts.is_none_or(|n| n <= 4096 * 65536),
            "gpu_experts exceeds schema capacity"
        );
        ensure!(
            l.ple_queue_depth.is_none_or(|n| (1..=64).contains(&n)),
            "ple_queue_depth outside 1..64"
        );
        Ok(l)
    }
    pub(crate) fn load(environment: &str) -> Result<Self> {
        super::profile::environment(environment).map_err(anyhow::Error::msg)?;
        let Some(base) = std::env::var_os("LOCALAPPDATA") else {
            return Ok(Self::default());
        };
        let path = PathBuf::from(base)
            .join("Spud/locks/v1")
            .join(format!("{environment}.json"));
        let f = match File::open(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            f => f.with_context(|| format!("opening {}", path.display()))?,
        };
        let mut data = Vec::new();
        f.take(4097).read_to_end(&mut data)?;
        Self::parse(&data).with_context(|| format!("invalid tuning locks in {}", path.display()))
    }
    pub(crate) fn without_cli(mut self, args: &ArgMatches) -> Self {
        let explicit = |key: &str| {
            args.ids().any(|id| id.as_str() == key)
                && args.value_source(key) == Some(ValueSource::CommandLine)
        };
        if explicit("threads") {
            self.threads = None;
        }
        if explicit("prefill_chunk") {
            self.prefill_chunk = None;
        }
        if explicit("gpu_experts") || explicit("auto_gpu_experts") {
            self.gpu_experts = None;
        }
        if explicit("ple_queue_depth") {
            self.ple_queue_depth = None;
        }
        self
    }

    pub(crate) fn contains(self, key: &str) -> bool {
        match key {
            "threads" => self.threads.is_some(),
            "prefill_chunk" => self.prefill_chunk.is_some(),
            "gpu_experts" => self.gpu_experts.is_some(),
            "ple_queue_depth" => self.ple_queue_depth.is_some(),
            _ => false,
        }
    }

    // Only plan, serve and bench own flattened Limits and call apply.
    // Chat delegates to serve, optimize merges its typed options separately,
    // and resident is an unprofiled raw replay with no environment.
    pub(crate) fn for_matches(args: &ArgMatches) -> Result<Option<Self>> {
        if !args.ids().any(|id| id.as_str() == "environment") {
            return Ok(None);
        }
        args.try_get_one::<String>("environment")?
            .map(|env| Self::load(env).map(|l| l.without_cli(args)))
            .transpose()
    }
    pub(crate) fn apply(limits: &mut super::Limits, args: &ArgMatches) -> Result<()> {
        let Some(locks) = Self::for_matches(args)? else {
            return Ok(());
        };
        if let Some(v) = locks.threads {
            limits.threads = Some(v);
        }
        if let Some(v) = locks.prefill_chunk {
            limits.prefill_chunk = v;
        }
        if let Some(v) = locks.ple_queue_depth {
            limits.ple_queue_depth = v;
        }
        if let Some(v) = locks.gpu_experts {
            limits.gpu_experts = Some(v);
        }
        limits.locks = locks;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
