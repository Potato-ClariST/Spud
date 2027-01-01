//! Cache exactly one successful bandwidth-driven tile retry. A matching
//! stamp permits the normal smaller-tile transition, never a saved byte
//! budget, address or arbitrary setting. The usual live probe still runs.
use super::{History, Model};
use crate::{hip, resident::serve::Options};
use sha2::{Digest, Sha256};
use std::{fs, io::Write, path::PathBuf, time::Duration};

pub(in crate::resident::serve) struct Resume {
    path: PathBuf,
    signature: [u8; 32],
    expected: usize,
    observed: bool,
}

impl Resume {
    fn path(model: &[u8; 32]) -> anyhow::Result<PathBuf> {
        Ok(History::root()?
            .join("tile-v1")
            .join(format!("{}.stamp", hex::encode(model))))
    }

    pub(super) fn clear(model: &[u8; 32]) -> anyhow::Result<()> {
        match fs::remove_file(Self::path(model)?) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }

    pub(in crate::resident::serve) fn start(
        options: &mut Options,
        pack: &Model,
        allow: bool,
        reloads: &mut usize,
    ) -> Option<Self> {
        if !(allow
            && options.preload_resume
            && options.allow_smaller_tile
            && options.depth.two
            && options.rolling_experts
            && options.limits.profile.active())
            || options.skew_experts
            || options.limits.balance_experts
            || options.limits.mirror_from.is_some()
        {
            return None;
        }
        // auto_gpu_experts is a ceiling, often the model's entire bank.
        let requested = options.limits.profile.measured_experts()?;
        let expected = requested as usize;
        if requested > options.auto_gpu_experts? {
            return None;
        }
        let path = Self::path(&pack.directory_digest).ok()?;
        let device = hip::readings().ok()?;
        let l = &options.limits;
        // Bucket live headroom so small fluctuations do not invalidate a
        // hint, but a different capacity or pressure regime starts afresh.
        let data = serde_json::json!([
            env!("CARGO_PKG_VERSION"),
            hex::encode(pack.directory_digest),
            l.profile.key.as_deref()?,
            device.arch,
            device.device_id,
            device.driver,
            device.display_driver,
            device.runtime,
            device.hip_total,
            device.hip_free >> 26,
            device.dxgi_budget >> 26,
            device.dxgi_budget.saturating_sub(device.dxgi_used) >> 26,
            l.ctx,
            l.prefill_chunk,
            l.kernels,
            expected,
            options.preload_parallel
        ]);
        let signature = Sha256::digest(data.to_string().as_bytes()).into();
        let hint = Self {
            path,
            signature,
            expected,
            observed: false,
        };
        if hint.matches() && options.try_smaller_tile() {
            options.auto_gpu_experts = Some(requested);
            *reloads += 1;
            eprintln!(
                "Expert resume: recheck {}-row tile at {} experts",
                options.limits.prefill_chunk, expected
            );
            return None;
        }
        Some(hint)
    }

    fn matches(&self) -> bool {
        let Ok(meta) = self.path.metadata() else {
            return false;
        };
        meta.len() == 32
            && meta
                .modified()
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|d| d < Duration::from_secs(6 * 3600))
            && fs::read(&self.path).is_ok_and(|v| v == self.signature)
    }

    pub(in crate::resident::serve) fn retry(&mut self, slow: bool, attempts: usize, count: usize) {
        self.observed = slow && attempts == 0 && count == self.expected;
    }

    pub(in crate::resident::serve) fn healthy(&self, attempts: usize, count: usize) {
        if self.observed
            && attempts == 1
            && count == self.expected
            && let Err(e) = self.write()
        {
            eprintln!("Could not save expert tile hint: {e}");
        }
    }

    fn write(&self) -> std::io::Result<()> {
        fs::create_dir_all(self.path.parent().unwrap())?;
        let temp = self
            .path
            .with_extension(format!("{}.tmp", std::process::id()));
        let mut file = fs::File::create_new(&temp)?;
        let result = file.write_all(&self.signature);
        drop(file);
        if let Err(e) = result.and_then(|_| fs::rename(&temp, &self.path)) {
            let _ = fs::remove_file(temp);
            return Err(e);
        }
        Ok(())
    }
}

#[test]
fn only_one_verified_retry_can_seed_the_same_configuration() -> anyhow::Result<()> {
    let path = std::env::temp_dir().join(format!(
        "spud-hint-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let mut hint = Resume {
        path,
        signature: [1; 32],
        expected: 77,
        observed: false,
    };
    hint.retry(false, 0, 77);
    hint.healthy(1, 77);
    assert!(!hint.matches());
    hint.retry(true, 0, 77);
    hint.healthy(1, 76);
    hint.healthy(2, 77);
    assert!(!hint.matches());
    hint.healthy(1, 77);
    assert!(hint.matches());
    hint.signature[0] = 2;
    assert!(!hint.matches());
    fs::write(&hint.path, [0; 3])?;
    assert!(!hint.matches());
    fs::remove_file(&hint.path)?;
    Ok(())
}
