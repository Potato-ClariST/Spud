//! One release policy for interactive CLI launches and the desktop worker.
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use semver::Version;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    env, fs,
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    sync::mpsc,
    time::Duration,
};

const CURRENT: &str = env!("CARGO_PKG_VERSION");
const API: &str = "https://api.github.com/repos/Potato-ClariST/Spud/releases?per_page=100";
const RELEASES: &str = "https://github.com/Potato-ClariST/Spud/releases/tag";
const SETTINGS: &str = "updates.json";

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    Stable,
    Beta,
    Off,
}

#[derive(Deserialize, Serialize)]
struct Release {
    tag_name: String,
    prerelease: bool,
    draft: bool,
}

#[derive(Serialize, Debug)]
struct Update {
    tag: String,
    prerelease: bool,
}

impl Update {
    fn notice(&self) -> String {
        let kind = if self.prerelease {
            "pre-release"
        } else {
            "stable"
        };
        format!(
            "Spud {} ({kind}) available (installed {CURRENT})  {RELEASES}/{}",
            self.tag, self.tag
        )
    }
}

fn newest(releases: &[Release], channel: Channel, current: &Version) -> Option<Update> {
    releases
        .iter()
        .filter_map(|r| {
            if r.draft || channel == Channel::Off || r.tag_name.len() > 128 {
                return None;
            }
            let tag = &r.tag_name;
            let version = Version::parse(tag.strip_prefix('v').unwrap_or(tag)).ok()?;
            let prerelease = r.prerelease || !version.pre.is_empty();
            if (prerelease && channel == Channel::Stable)
                || !version.cmp_precedence(current).is_gt()
            {
                return None;
            }
            Some((
                version,
                Update {
                    tag: tag.clone(),
                    prerelease,
                },
            ))
        })
        .max_by(|(a, x), (b, y)| {
            a.cmp_precedence(b)
                .then_with(|| y.prerelease.cmp(&x.prerelease))
        })
        .map(|(_, update)| update)
}

fn home() -> Result<PathBuf> {
    let root = env::var_os("LOCALAPPDATA").context("LOCALAPPDATA is unset")?;
    let root = PathBuf::from(root);
    ensure!(root.is_absolute(), "LOCALAPPDATA must be an absolute path");
    Ok(root.join("Spud/Desktop"))
}

fn channel(home: &Path) -> Result<Channel> {
    match fs::read(home.join(SETTINGS)) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes)?),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Channel::Stable),
        Err(e) => Err(e.into()),
    }
}

fn save(home: &Path, value: Channel) -> Result<()> {
    fs::create_dir_all(home)?;
    let temp = home.join(format!("updates.{}.tmp", std::process::id()));
    fs::write(&temp, serde_json::to_vec(&value)?)?;
    fs::rename(temp, home.join(SETTINGS))?;
    Ok(())
}

fn fetch() -> Result<Vec<Release>> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(5)))
        .max_redirects(0)
        .user_agent("Spud-Update-Check")
        .build()
        .into();
    let mut response = agent
        .get(API)
        .header("Accept", "application/vnd.github+json")
        .call()?;
    ensure!(response.status().is_success(), "Unexpected GitHub response");
    let body = response
        .body_mut()
        .with_config()
        .limit(4 * 1024 * 1024)
        .read_to_vec()?;
    Ok(serde_json::from_slice(&body)?)
}

fn check(
    home: &Path,
    mode: Channel,
    automatic: bool,
    load: impl FnOnce() -> Result<Vec<Release>>,
) -> Result<Option<Update>> {
    if mode == Channel::Off {
        return Ok(None);
    }
    let current = Version::parse(CURRENT)?;
    let cache = home.join("releases.json");
    if automatic
        && let Ok(meta) = fs::metadata(&cache)
        && meta.len() <= 64 * 1024
        && meta
            .modified()?
            .elapsed()
            .is_ok_and(|age| age < Duration::from_secs(900))
        && let Ok(bytes) = fs::read(&cache)
        && let Ok(items) = serde_json::from_slice::<Vec<Release>>(&bytes)
    {
        return Ok(newest(&items, mode, &current));
    }
    let items = load().context("Could not check Spud releases on GitHub")?;
    // Only cache the tags and release flags. A read-only profile is fine.
    if fs::create_dir_all(home).is_ok() {
        let _ = fs::write(cache, serde_json::to_vec(&items)?);
    }
    Ok(newest(&items, mode, &current))
}

pub fn run(set: Option<Channel>, json: bool) -> Result<()> {
    let home = home()?;
    let mode = if let Some(value) = set {
        save(&home, value)?;
        value
    } else {
        channel(&home)?
    };
    let update = if set.is_none() {
        check(&home, mode, false, fetch)?
    } else {
        None
    };
    if json {
        println!(
            "{}",
            json!({"channel":mode,"current":CURRENT,"update":update})
        );
    } else if set.is_some() || mode == Channel::Off {
        println!(
            "Spud update channel: {}",
            mode.to_possible_value().unwrap().get_name()
        );
    } else if let Some(update) = update {
        println!("{}", update.notice());
    } else {
        println!("No newer Spud release on the {mode:?} channel (installed {CURRENT}).");
    }
    Ok(())
}

// Run alongside the command. Give short interactive commands a bounded chance
// to show the first result even when the release cache is empty.
pub struct Startup(mpsc::Receiver<()>);
impl Drop for Startup {
    fn drop(&mut self) {
        let _ = self.0.recv_timeout(Duration::from_secs(1));
    }
}

pub fn startup() -> Option<Startup> {
    if !io::stderr().is_terminal() || env::var_os("SPUD_NO_UPDATE_CHECK").is_some() {
        return None;
    }
    let home = home().ok()?;
    let mode = channel(&home).ok()?;
    if mode == Channel::Off {
        return None;
    }
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("spud-updates".into())
        .spawn(move || {
            if let Ok(Some(update)) = check(&home, mode, true, fetch) {
                eprintln!("{}", update.notice());
            }
            let _ = tx.send(());
        })
        .ok()?;
    Some(Startup(rx))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn release(tag: &str, prerelease: bool) -> Release {
        Release {
            tag_name: tag.into(),
            prerelease,
            draft: false,
        }
    }

    #[test]
    fn channels_filter_flags_and_tags_and_use_semantic_order() {
        let current = Version::parse("1.0.0").unwrap();
        let list = [
            release("v1.10.0", false),
            release("v1.9.9", false),
            release("v2.0.0-beta.10", true),
            release("v2.0.0-beta.2", true),
            release("v1.11.0-rc.1", false),
            release("1.12.0", true),
            release("latest", false),
            release("v3.0.0/other", false),
            Release {
                draft: true,
                ..release("v4.0.0", false)
            },
        ];
        let stable = newest(&list, Channel::Stable, &current).unwrap();
        assert_eq!(stable.tag, "v1.10.0");
        assert!(!stable.prerelease);
        let beta = newest(&list, Channel::Beta, &current).unwrap();
        assert_eq!(beta.tag, "v2.0.0-beta.10");
        assert!(beta.prerelease);
        assert_eq!(
            newest(&list[4..], Channel::Beta, &current).unwrap().tag,
            "1.12.0"
        );
        assert!(newest(&list, Channel::Off, &current).is_none());
    }

    #[test]
    fn final_supersedes_beta_without_downgrading_or_comparing_build_ids() {
        let list = [release("v2.0.0-beta.2", true), release("2.0.0", false)];
        let beta = Version::parse("2.0.0-beta.2").unwrap();
        for mode in [Channel::Stable, Channel::Beta] {
            assert_eq!(newest(&list, mode, &beta).unwrap().tag, "2.0.0");
            assert!(newest(&list, mode, &Version::parse("2.0.1").unwrap()).is_none());
            assert!(
                newest(
                    &[release("v2.0.0+new", false)],
                    mode,
                    &Version::parse("2.0.0").unwrap()
                )
                .is_none()
            );
        }
    }

    #[test]
    fn shared_setting_and_cached_releases_work_offline() -> Result<()> {
        let home = env::temp_dir().join(format!("spud-updates-{}", std::process::id()));
        fs::create_dir(&home)?;
        assert_eq!(channel(&home)?, Channel::Stable);
        save(&home, Channel::Beta)?;
        assert_eq!(fs::read_to_string(home.join(SETTINGS))?, r#""beta""#);
        let update = check(&home, channel(&home)?, false, || {
            Ok(vec![release("v999.0.0-beta.1", true)])
        })?
        .unwrap();
        assert!(update.prerelease);
        save(&home, Channel::Stable)?;
        assert!(check(&home, channel(&home)?, true, || panic!("cache missed"))?.is_none());
        assert!(check(&home, Channel::Stable, false, || anyhow::bail!("offline")).is_err());
        fs::write(home.join(SETTINGS), r#""off""#)?;
        assert!(check(&home, channel(&home)?, false, || panic!("disabled"))?.is_none());
        fs::remove_file(home.join(SETTINGS))?;
        fs::remove_file(home.join("releases.json"))?;
        fs::remove_dir(home)?;
        Ok(())
    }
}
