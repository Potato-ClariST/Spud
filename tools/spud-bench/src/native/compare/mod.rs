//! Matched, fresh-process trials. Never send prompts to an external endpoint.
use super::*;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{BufRead, BufReader, Write},
};
use stream::{Answer, Worker};
mod cases;
mod opencode;
mod resident;
use Suite::*;

#[derive(Clone, Copy, clap::ValueEnum, PartialEq, Debug)]
enum Suite {
    Mtp,
    Refresh,
    Projection,
    Kv,
    Split,
    Thinking,
    Xl,
    Browser,
    Placement,
    Vocab,
    Dflash,
    History,
    Depth,
    PhaseC,
    Replay,
}
#[derive(clap::Args)]
pub struct Options {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, value_enum)]
    suite: Suite,
    /// New directory for per-trial JSONL results. Omit to write to stdout.
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long,default_value="1",value_parser=clap::value_parser!(u32).range(1..=100))]
    runs: u32,
    #[arg(long, default_value = "42")]
    seed: u32,
    #[arg(long)]
    ctx: Option<u64>,
    #[arg(long)]
    gpu_mib: Option<u64>,
    #[arg(long)]
    prefill_chunk: Option<u64>,
    /// Comma-separated expert counts for placement. Single count for other suites.
    #[arg(long,value_delimiter=',',value_parser=clap::value_parser!(u32).range(0..=10240))]
    gpu_experts: Vec<u32>,
    /// Select named workloads.
    #[arg(long, value_delimiter = ',')]
    cases: Vec<String>,
    /// Select specific variants, e.g. plain,short.
    #[arg(long, value_delimiter = ',')]
    modes: Vec<String>,
    /// Plain UTF-8 resident prompt, required for KV and split.
    #[arg(long)]
    prompt_file: Option<PathBuf>,
    /// Capture tool-free envelopes using an installed opencode-cli.exe.
    #[arg(long, conflicts_with = "requests")]
    opencode: Option<PathBuf>,
    /// JSONL Chat Completions bodies for matched streaming replay.
    #[arg(long)]
    requests: Option<PathBuf>,
    /// Compare MTP-2 shortlist against a trusted earlier Spud executable.
    #[arg(long, conflicts_with = "modes")]
    control: Option<PathBuf>,
    /// Use FP32 sparse page scores (automatic with --control).
    #[arg(long)]
    exact_scores: bool,
    /// Write the two plain continuations consumed by SPUD_MTP_REPLAY.
    #[arg(long, requires = "out")]
    replay_fixtures: bool,
    #[arg(long)]
    dflash2: Option<PathBuf>,
    #[arg(long,default_value="256",value_parser=clap::value_parser!(u32).range(2..))]
    generate: u32,
    #[arg(long)]
    trust_verified: bool,
    /// Print the trial matrix without opening the pack or GPU.
    #[arg(long)]
    dry_run: bool,
}
impl Options {
    fn variants(&self) -> Result<Vec<String>> {
        if self.control.is_some() {
            ensure!(self.suite == Mtp, "--control requires --suite mtp");
            return Ok(vec!["control".into(), "candidate".into()]);
        }
        let names: &[&str] = match self.suite {
            Mtp => &["plain", "one-full", "one-short", "full", "short"],
            Refresh => &["plain", "sync", "async", "off"],
            Projection => &["plain", "packed", "shared"],
            Kv => &[
                "plain-q8",
                "plain-q4",
                "mtp-q8",
                "mtp-q4",
                "plain-nvfp4",
                "mtp-nvfp4",
                "balanced-q4",
            ],
            Split => &["fixed", "dedicated"],
            Thinking => &["greedy", "balanced", "thinking"],
            Xl | Browser => &["sampled"],
            Placement => {
                return Ok(if self.gpu_experts.is_empty() {
                    vec!["2850".into(), "3100".into()]
                } else {
                    self.gpu_experts.iter().map(u32::to_string).collect()
                });
            }
            Vocab => &[
                "adaptive",
                "shortlist",
                "full",
                "hk",
                "hybrid",
                "adaptive-two",
            ],
            Dflash => &["mtp2", "dflash2"],
            History => &["cold", "seeded"],
            Depth => &["plain", "mtp1", "mtp2"],
            PhaseC | Replay => &[
                "plain",
                "mtp1",
                "mtp2",
                "ngram",
                "combined",
                "mtp5",
                "ngram5",
                "combined5",
                "mixed5",
            ],
        };
        if self.modes.is_empty() {
            return Ok(names.iter().map(|s| s.to_string()).collect());
        }
        ensure!(
            self.modes.iter().all(|s| names.contains(&s.as_str())),
            "available modes {names:?}"
        );
        Ok(self.modes.clone())
    }
    fn command(
        &self,
        resident: bool,
        experts: Option<u32>,
        tile: u64,
        kv: &str,
    ) -> Result<Command> {
        let mut c = cli(if resident { "resident" } else { "serve" })?;
        if !resident {
            c.arg("--no-profile");
            if self.exact_scores {
                c.arg("--exact-scores");
            }
        } else {
            c.arg("--promote-experts");
        }
        c.arg("--model")
            .arg(&self.model)
            .args(KERNELS)
            .args(["--elastic-experts", "--threads", "8", "--trust-verified"])
            .arg("--ctx")
            .arg(
                self.ctx
                    .unwrap_or(match self.suite {
                        Xl | Browser => 65536,
                        Depth | Vocab | Placement => 131072,
                        _ => 262144,
                    })
                    .to_string(),
            )
            .arg("--gpu-mib")
            .arg(
                self.gpu_mib
                    .unwrap_or(
                        if matches!(self.suite, Dflash | History | Placement | Vocab | Depth) {
                            13056
                        } else {
                            12288
                        },
                    )
                    .to_string(),
            )
            .arg("--prefill-chunk")
            .arg(self.prefill_chunk.unwrap_or(tile).to_string())
            .args([
                "--kv-k",
                if kv == "nvfp4" { kv } else { "q8" },
                "--kv-v",
                kv,
            ]);
        if let Some(n) = experts {
            c.arg("--gpu-experts").arg(n.to_string());
        }
        Ok(c)
    }
    fn server(&self, mode: &str) -> Result<Command> {
        let compact = matches!(self.suite, Vocab | Depth | Placement);
        let experts = match self.suite {
            Placement => Some(mode.parse()?),
            _ => self.gpu_experts.first().copied().or(match self.suite {
                Xl | Browser => None,
                Depth | Vocab => Some(5220),
                Dflash | History => Some(3500),
                _ => Some(2976),
            }),
        };
        let mut c = self.command(
            false,
            experts,
            if compact { 1024 } else { 2048 },
            if compact { "nvfp4" } else { "q8" },
        )?;
        if matches!(self.suite, Xl | Browser) {
            c.arg("--gpu-prompt-groups");
        }
        if mode == "dflash2" {
            c.arg("--dflash2").arg(
                self.dflash2
                    .as_ref()
                    .context("--dflash2 directory is required")?,
            );
        } else if self.suite == Vocab {
            c.arg("--mtp-2");
            match mode {
                "adaptive" => {
                    c.arg("--mtp-adaptive-vocab");
                }
                "shortlist" => {
                    c.arg("--mtp-shortlist");
                }
                "full" => {}
                _ => {
                    c.args(["--mtp-vocab", mode]);
                }
            }
        } else if matches!(self.suite, Depth | Replay | PhaseC) {
            c.args(match mode {
                "plain" => vec![],
                "mtp1" => vec!["--mtp-1"],
                "mtp2" => vec!["--mtp-2"],
                "ngram" => vec!["--ngram"],
                "combined" => vec!["--mtp-2", "--ngram"],
                "mtp5" => vec!["--mtp-5"],
                "ngram5" => vec!["--ngram-5"],
                "combined5" => vec!["--mtp-5", "--ngram-5"],
                "mixed5" => vec!["--mtp-2", "--ngram-5"],
                _ => unreachable!(),
            });
            if mode.starts_with("mtp") || mode.starts_with("combined") || mode == "mixed5" {
                c.arg(if self.suite == Depth {
                    "--mtp-shortlist"
                } else {
                    "--mtp-adaptive-vocab"
                });
            }
        } else {
            c.args(["--mtp-2", "--mtp-adaptive-vocab"]);
        }
        Ok(c)
    }
}

fn digest(data: impl AsRef<[u8]>) -> String {
    hex::encode(Sha256::digest(data))
}
struct Results {
    writer: Box<dyn Write>,
    files: Value,
    binary: String,
    expected_trials: usize,
    refs: HashMap<String, String>,
}
impl Results {
    fn emit(&mut self, mut row: Value) -> Result<()> {
        row["expected_trials"] = self.expected_trials.into();
        row["binary"] = self.binary.clone().into();
        writeln!(self.writer, "{row}")?;
        self.writer.flush()?;
        Ok(())
    }
    fn check(&self, o: &Options) -> Result<()> {
        ensure!(
            identity(&o.model)? == self.files,
            "pack or executable changed during comparison"
        );
        Ok(())
    }
}
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn isolated_history(c: &mut Command) -> Result<Scratch> {
    let dir = env::temp_dir().join(format!("spud-bench-{:016x}", getrandom::u64()?));
    fs::create_dir(&dir)?;
    let scratch = Scratch(dir);
    c.env("LOCALAPPDATA", &scratch.0).arg("--expert-history");
    Ok(scratch)
}

// Only the synthetic prior survives between trials. Each worker writes to its own directory.
struct Prior {
    name: std::ffi::OsString,
    counts: Vec<u8>,
}
impl Prior {
    fn restore(&self, c: &mut Command) -> Result<Scratch> {
        let scratch = isolated_history(c)?;
        let root = scratch.0.join("Spud/expert-history/v1");
        fs::create_dir_all(&root)?;
        fs::write(root.join(&self.name), &self.counts)?;
        Ok(scratch)
    }
}
fn train(c: &mut Command) -> Result<Prior> {
    let scratch = isolated_history(c)?;
    let w = Worker::start(c)?;
    let mut b = workload::body("How many functions?", false);
    b["messages"][0]["content"] = format!(
        "{}\nHow many functions?",
        (0..128)
            .map(|i| format!("def cost_{i}(x): return {i} * x + {}\n", i % 9))
            .collect::<String>()
    )
    .into();
    b["reasoning_effort"] = "off".into();
    b["temperature"] = 0.into();
    b["max_tokens"] = 16.into();
    w.request(&b)?;
    for _ in 0..100 {
        if let Ok(files) = fs::read_dir(scratch.0.join("Spud/expert-history/v1")) {
            for f in files {
                let f = f?;
                if f.path().extension().is_some_and(|e| e == "counts")
                    && f.metadata()?.len() == 41000
                {
                    return Ok(Prior {
                        name: f.file_name(),
                        counts: fs::read(f.path())?,
                    });
                }
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    bail!("missing bounded history")
}

fn check_mode(mode: &str, metrics: &Value, allow_fallback: bool) -> Result<()> {
    let configured = match mode {
        "plain" => "off",
        "mtp1" => "mtp-1",
        "dflash2" => "dflash2",
        "ngram" => "ngram",
        "combined" => "mtp-2+ngram",
        "mtp5" => "mtp-5",
        "ngram5" => "ngram-5",
        "combined5" => "mtp-5+ngram-5",
        "mixed5" => "mtp-2+ngram-5",
        _ => "mtp-2",
    };
    ensure!(
        metrics["configured_depth"] == configured
            && (metrics["speculation"] == configured
                || (allow_fallback && metrics["speculation"] == "off")),
        "unexpected decoding mode for {mode}"
    );
    Ok(())
}

mod run;
pub use run::run;
// 64-column expert tiles and 16-triple transfers return the same bytes
// as the defaults and prefill faster. Keep score switches out of this
// list, which is also passed to earlier comparison executables.
const KERNELS: [&str; 6] = [
    "--stream-experts",
    "--wide-experts",
    "--stage-16",
    "--device-routing",
    "--packed-kv",
    "--fused-decode",
];

fn answer_hash(answer: &Answer) -> String {
    hex::encode(Sha256::digest(
        json!([
            answer.content,
            answer.reasoning,
            answer.calls,
            answer.finish,
            answer.usage
        ])
        .to_string(),
    ))
}

pub fn check_variants(
    mut validate: impl FnMut(&Command) -> Result<()>,
    dflash: bool,
) -> Result<()> {
    use clap::{Parser, ValueEnum};
    for &suite in Suite::value_variants() {
        let name = suite.to_possible_value().unwrap();
        let cli = crate::Cli::try_parse_from([
            "spud",
            "compare",
            "--suite",
            name.get_name(),
            "--model",
            "unused",
            "--dflash2",
            "draft",
        ])?;
        let crate::Command::Compare(o) = cli.command else {
            unreachable!()
        };
        for mode in o.variants()? {
            if mode == "dflash2" && !dflash {
                continue;
            }
            let c = if matches!(suite, Mtp | Projection | Refresh | Kv | Split) {
                let (mut c, _, _) = resident::configuration(&o, &mode)?;
                c.args(["--prompt", "test"]);
                c
            } else {
                o.server(&mode)?
            };
            validate(&c).with_context(|| format!("{suite:?} {mode}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
