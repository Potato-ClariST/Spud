//! The tier planner chooses a fresh placement within the live budgets.
//! Only the measured prompt tile, lookup policy and resource ceilings persist.
use super::*;
use serde::Serialize;
use std::path::Path;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DirectSettings {
    pub ctx: u64,
    pub prefill_chunk: u64,
    pub gpu_mib: Option<u64>,
    pub host_headroom_mib: u64,
    pub kv_v: KvValue,
    pub ngram: bool,
}

impl DirectSettings {
    pub(crate) fn from_limits(l: &Limits) -> Self {
        Self {
            ctx: l.ctx,
            prefill_chunk: l.prefill_chunk,
            gpu_mib: l.gpu_mib,
            host_headroom_mib: l.host_headroom_mib,
            kv_v: l.kernels.kv_v,
            ngram: l.ngram,
        }
    }
    pub(crate) fn validate(&self, mode: &str) -> Result<()> {
        ensure!(
            (crate::plan::tune::MIN_CTX..=1048576).contains(&self.ctx)
                && (128..=8192.min(self.ctx)).contains(&self.prefill_chunk)
                && self.kv_v == KvValue::Q8
                && self.gpu_mib != Some(0)
                && match mode {
                    "ngram" => self.ngram,
                    "off" | "dflash2" => !self.ngram,
                    _ => false,
                },
            "invalid direct tuning settings"
        );
        mib(self.host_headroom_mib)?;
        if let Some(cap) = self.gpu_mib {
            mib(cap)?;
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct DirectProfile {
    schema: u32,
    kind: String,
    profile_key: String,
    environment: String,
    speculation: String,
    settings: DirectSettings,
}

pub(super) fn parse_direct(
    data: &[u8],
    key: &str,
    name: &str,
    mode: &str,
) -> Result<DirectSettings> {
    let p: DirectProfile = serde_json::from_slice(data)?;
    ensure!(
        p.schema == 2
            && p.kind == KIND
            && p.profile_key == key
            && p.environment == name
            && (mode == p.speculation
                || (mode == "auto" && matches!(p.speculation.as_str(), "off" | "ngram"))),
        "direct profile identity mismatch"
    );
    p.settings.validate(&p.speculation)?;
    Ok(p.settings)
}

impl Options {
    pub(crate) fn resolve_direct(
        &self,
        pack: &Model,
        l: &mut Limits,
        args: &ArgMatches,
        draft: Option<&Path>,
    ) -> Result<()> {
        let mode = if draft.is_some() {
            "dflash2"
        } else if l.ngram {
            "ngram"
        } else if l.no_mtp {
            "off"
        } else {
            "auto"
        };
        let hardware = crate::hardware::identity(&crate::hip::readings()?, Some(pack))?;
        let flags = |name| {
            args.try_get_one::<bool>(name)
                .ok()
                .flatten()
                .copied()
                .unwrap_or(false)
        };
        let files = if let Some(p) = draft {
            let paths = if p.is_dir() {
                vec![p.join("model.safetensors"), p.join("config.json")]
            } else {
                vec![p.to_owned()]
            };
            Some(spud_control::identity(&paths)?)
        } else {
            None
        };
        // A direct checkpoint and the optional packing/verification policies
        // change both workload and the bytes left for target layers.
        let tag = hex::encode(Sha256::digest(serde_json::to_vec(&(
            if pack
                .spec
                .dense_rules
                .as_ref()
                .is_some_and(|r| !r.graph.tied)
            {
                "direct-mapped-input-v2"
            } else {
                "direct-v1"
            },
            files,
            l.kernels.q8_prompt,
            flags("dflash_q8"),
            flags("adaptive_window"),
            flags("dflash_shortlist"),
            env::var("SPUD_NC_CACHE_PERCENT").ok(),
            env::var("SPUD_MUSE_IQ_REPACK").ok(),
            env::var("SPUD_MUSE_GRAPH").ok(),
        ))?));
        let key = placement_key(&Subject {
            environment: &self.environment,
            mode,
            manifest: pack.directory_digest,
            dflash: Some(&tag),
            hardware: &hardware,
        })?;
        l.profile.hardware = Some(hardware);
        l.profile.key = Some(key.clone());
        if draft.is_some() {
            l.profile.dflash_digest = Some(tag);
        }
        l.profile.status = if self.no_profile {
            "disabled"
        } else if l.nc_mtp.is_some() || l.mmproj.is_some() || l.ngram5 {
            "manual"
        } else {
            "missing"
        };
        if l.profile.status != "missing" {
            return Ok(());
        }
        let saved = read_bytes(&key).and_then(|bytes| {
            bytes
                .map(|b| {
                    let s = parse_direct(&b, &key, &self.environment, mode)?;
                    let max =
                        crate::plan::tile::max_rows(pack.spec.is_nemochonk(), l.kernels.q8_prompt);
                    ensure!(
                        s.prefill_chunk <= max as u64,
                        "invalid tile for this backend"
                    );
                    Ok::<_, anyhow::Error>(s)
                })
                .transpose()
        });
        let s = match saved {
            Ok(Some(s)) => s,
            Ok(None) => return Ok(()),
            Err(e) => {
                l.profile.status = "invalid";
                eprintln!("Ignoring invalid direct profile: {e}");
                return Ok(());
            }
        };
        let pinned = |k| l.locks.contains(k) || crate::plan::tune::pinned(args, k);
        if !pinned("ctx") {
            l.ctx = s.ctx;
        }
        if !pinned("host_headroom_mib") {
            l.host_headroom_mib = s.host_headroom_mib;
        }
        l.gpu_mib = l.gpu_mib.or(s.gpu_mib);
        if !pinned("prefill_chunk") {
            l.prefill_chunk = s.prefill_chunk.min(l.ctx);
            l.auto_tile = true;
        }
        l.ngram = s.ngram;
        l.profile.status = if l.ctx != s.ctx
            || l.prefill_chunk != s.prefill_chunk
            || l.gpu_mib != s.gpu_mib
            || l.host_headroom_mib != s.host_headroom_mib
            || l.mapped_mib.is_some()
            || l.host_mib.is_some()
        {
            "overridden"
        } else {
            "applied"
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mode_and_geometry_are_bound_to_the_profile() -> Result<()> {
        let mut p = serde_json::json!({"schema":2,"kind":KIND,"profile_key":"key","environment":"test","speculation":"ngram",
            "settings":{"ctx":4096,"prefill_chunk":2048,"kv_v":"q8","ngram":true,"gpu_mib":null,"host_headroom_mib":2048}});
        let decode = |v: &serde_json::Value, mode| {
            parse_direct(&serde_json::to_vec(v)?, "key", "test", mode)
        };
        assert!(decode(&p, "auto")?.ngram);
        assert!(decode(&p, "dflash2").is_err());
        p["settings"]["prefill_chunk"] = 8192.into();
        assert!(decode(&p, "ngram").is_err());
        p["settings"]["prefill_chunk"] = 2048.into();
        p["settings"]["ngram"] = false.into();
        assert!(decode(&p, "auto").is_err());
        Ok(())
    }
}
