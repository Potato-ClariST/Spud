use anyhow::{Result, ensure};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use serde_json::json;
use spud_reference::{Gemv, Model, Scalar, State};
use std::path::PathBuf;

use spud_chat::{chat, tokenizer};
#[cfg(any(test, feature = "hip"))]
mod draw;

// The test target compiles the same HTTP, authentication and sampling code
// without constructing a resident inference worker or a HIP context.
#[cfg(all(test, not(feature = "hip")))]
#[allow(dead_code)]
mod resident {
    mod vision {
        include!("resident/vision/report.rs");
    }
    mod serve {
        mod access;
        mod api;
        fn benchmark_token_events() -> bool {
            false
        }
        mod output;
        mod registry;
        mod sample;
        use registry::ModelRegistry;
    }
}

#[cfg(feature = "hip")]
mod hardware;
#[cfg(feature = "hip")]
mod hip;
#[cfg(feature = "hip")]
mod native;
mod plan;
#[cfg(feature = "hip")]
mod resident;
mod updates;
#[cfg(feature = "hip")]
pub(crate) use resident::operators as ops;

#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check GitHub Releases or set the update channel shared with Spud Console.
    Updates {
        /// Save a channel without contacting GitHub. Beta includes stable releases.
        #[arg(long, value_enum)]
        channel: Option<updates::Channel>,
        #[arg(long)]
        json: bool,
    },
    /// Open local browser chat with a supported GGUF or Spud v2 pack.
    #[cfg(feature = "hip")]
    Chat(native::chat::Options),
    /// Choose a GPU, model, context length and local port by number.
    #[cfg(feature = "hip")]
    Menu,
    /// Measure, inspect or use a local placement profile.
    #[cfg(feature = "hip")]
    Optimize(native::optimize::Options),
    /// Detect CPU, HIP, display driver and optional pack and PLE storage capabilities.
    #[cfg(feature = "hip")]
    Hardware {
        #[arg(long)]
        ple: Option<PathBuf>,
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Run local acceptance checks or measure hardware tuning cases.
    #[cfg(feature = "hip")]
    Bench(resident::serve::bench::Options),
    /// Allocate the live plan and run a single stream with Q8 keys and values.
    #[cfg(feature = "hip")]
    Resident(resident::Options),
    /// Serve registered chat models, one resident model at a time.
    #[cfg(feature = "hip")]
    Serve(resident::serve::Options),
    /// Encode a text Chat Completions request from stdin without loading weights.
    ChatTokens {
        #[arg(long)]
        ple: Option<PathBuf>,
        #[arg(long)]
        model: PathBuf,
    },
    /// Estimate resident inference memory without allocating the working set.
    Plan(Box<plan::Options>),
    /// Verify a pack or fingerprint a complete GGUF source and check its companion.
    Verify {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        ple: Option<PathBuf>,
    },
    /// Encode plain text using the selected tokenizer.
    Tokenize {
        #[arg(long)]
        ple: Option<PathBuf>,
        #[arg(long)]
        model: PathBuf,
        #[arg(
            long,
            required_unless_present = "prompt_file",
            conflicts_with = "prompt_file"
        )]
        prompt: Option<String>,
        /// Read an entire UTF-8 prompt, preserving newlines across token boundaries.
        #[arg(long)]
        prompt_file: Option<PathBuf>,
    },
    /// Run a short, single-stream greedy fixture.
    Decode {
        #[arg(long)]
        ple: Option<PathBuf>,
        #[arg(long)]
        model: PathBuf,
        #[arg(
            long,
            value_delimiter = ',',
            required_unless_present = "prompt",
            conflicts_with = "prompt"
        )]
        tokens: Vec<u32>,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = 1)]
        generate: usize,
        #[arg(long, value_enum, default_value = "hip")]
        backend: Backend,
        /// Skip full payload checks only for a trusted, already verified, unchanged pair.
        #[arg(long)]
        trust_verified: bool,
    },
}

#[derive(Clone, Copy, PartialEq, ValueEnum, Debug)]
enum Backend {
    Reference,
    Hip,
    Compare,
}

fn device() -> Result<Box<dyn Gemv>> {
    #[cfg(feature = "hip")]
    {
        Ok(Box::new(hip::Device::open()?))
    }
    #[cfg(not(feature = "hip"))]
    anyhow::bail!("rebuild with --features hip and ROCM_PATH to use the GPU")
}

fn relative(a: &[f32], b: &[f32]) -> f64 {
    let mut denom = 0.;
    let mut diff = 0.;
    for (&x, &y) in a.iter().zip(b) {
        denom += f64::from(x).powi(2);
        diff += (f64::from(x) - f64::from(y)).powi(2);
    }
    (diff / denom.max(1e-30)).sqrt()
}

fn best(logits: &[f32]) -> u32 {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]).then(b.cmp(&a)))
        .unwrap() as u32
}

fn decode(mut pack: Model, mut tokens: Vec<u32>, generate: usize, backend: Backend) -> Result<()> {
    ensure!(
        !tokens.is_empty() && generate > 0 && generate <= 4096 && tokens.len() <= 4096 - generate,
        "short fixtures require 1..4096 tokens including generated output"
    );
    #[cfg(feature = "hip")]
    if pack.spec.is_nemochonk() && backend != Backend::Reference {
        let ctx = (tokens.len() + generate).max(512);
        let mut rt = resident::nemochonk::Runtime::configured(&pack, ctx, None)?;
        let mut pos = 0usize;
        while pos < tokens.len() {
            let end = (pos + rt.tile).min(tokens.len());
            rt.forward(&tokens[pos..end], end == tokens.len(), || false)?;
            pos = end;
        }
        let mut out = Vec::new();
        for step in 0..generate {
            let next = rt.sample_greedy()?;
            out.push(next);
            if step + 1 < generate {
                rt.forward(&[next], true, || false)?;
            }
        }
        println!("{}", serde_json::json!({"tokens": out}));
        return Ok(());
    }
    #[cfg(feature = "hip")]
    if pack.spec.dense_rules.is_some() && backend != Backend::Reference {
        return resident::transformer::decode(
            &pack,
            &tokens,
            generate,
            backend == Backend::Compare,
        );
    }
    if !pack.spec.is_qwen4() {
        ensure!(
            backend == Backend::Reference,
            "dense GQA requires the reference backend"
        );
        ensure!(
            pack.spec.dense_rules.is_none() && !pack.spec.is_nemochonk(),
            "direct transformers require the HIP backend"
        );
        let model = spud_reference::dense::DenseModel::load(&pack)?;
        let mut state = model.state(tokens.len() + generate)?;
        let n = tokens.len();
        let mut bytes = Vec::new();
        for i in 0..n + generate - 1 {
            let predict = i + 1 >= n;
            let v = state.step(tokens[i], predict)?;
            if predict {
                let id = best(&v);
                tokens.push(id);
                let special = pack.spec.special_tokens;
                if id == special.end || id == special.eos {
                    break;
                }
                bytes.extend(tokenizer::piece(&pack.inventory.tokenizer, id)?);
            }
        }
        println!(
            "{}",
            json!({"generated":&tokens[n..],"text":String::from_utf8_lossy(&bytes),"relative_l2":[]})
        );
        return Ok(());
    }
    ensure!(
        tokens.iter().copied().all(chat::is_text_token),
        "unsupported text token"
    );
    let mut primary: Box<dyn Gemv> = match backend {
        Backend::Reference => Box::new(Scalar),
        _ => device()?,
    };
    let mut state = State::default();
    let mut reference = State::default();
    let prompt = tokens.len();
    let mut bytes = Vec::new();
    let mut errors = Vec::new();
    for i in 0..prompt + generate - 1 {
        let predict = i + 1 >= prompt;
        let mut layers = vec![];
        let logits = state.step(&mut pack, primary.as_mut(), tokens[i], predict, |_, y| {
            if backend == Backend::Compare {
                layers.push(y.to_vec());
            }
            Ok(())
        })?;
        if backend == Backend::Compare {
            let mut per_layer = vec![];
            let cpu = reference.step(&mut pack, &mut Scalar, tokens[i], predict, |layer, y| {
                let err = relative(y, &layers[layer]);
                ensure!(
                    err <= 1e-3,
                    "token {i}, layer {layer} relative L2 error {err}"
                );
                per_layer.push(err);
                Ok(())
            })?;
            let logit_error = predict.then(|| relative(&cpu, &logits));
            ensure!(
                !predict || (best(&cpu) == best(&logits) && logit_error.unwrap() <= 1e-3),
                "token {i} logits disagree"
            );
            errors.push(json!({"layers":per_layer,"logits":logit_error}));
        }
        if predict {
            let id = best(&logits);
            tokens.push(id);
            if chat::terminal(id) {
                break;
            }
            bytes.extend(tokenizer::piece(&pack.inventory.tokenizer, id)?);
            eprintln!("generated token {id}");
        }
    }
    println!(
        "{}",
        json!({"generated":&tokens[prompt..],"text":String::from_utf8_lossy(&bytes),"relative_l2":errors})
    );
    Ok(())
}

fn main() -> Result<()> {
    #[cfg(feature = "hip")]
    if std::env::args_os().len() == 1
        && std::io::IsTerminal::is_terminal(&std::io::stdin())
        && std::io::IsTerminal::is_terminal(&std::io::stdout())
    {
        return native::menu::run();
    }
    // Retain clap's value sources, including explicit values equal to defaults.
    let command = Cli::command();
    // Only serve accepts a registration in place of a primary pack.
    #[cfg(feature = "hip")]
    let command = command.mut_subcommand("serve", |c| {
        c.mut_arg("model", |a| {
            a.required(false)
                .required_unless_present("register")
                .default_value(".")
        })
    });
    let matches = command.try_get_matches().unwrap_or_else(|e| {
        if e.kind() == clap::error::ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand {
            drop(updates::startup());
        }
        e.exit()
    });
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    let (_, supplied) = matches.subcommand().unwrap();
    let _update = (!matches!(cli.command, Command::Updates { .. })).then(updates::startup);
    match cli.command {
        Command::Updates { channel, json } => updates::run(channel, json),
        #[cfg(feature = "hip")]
        Command::Chat(options) => native::chat::run(options),
        #[cfg(feature = "hip")]
        Command::Menu => native::menu::run(),
        #[cfg(feature = "hip")]
        Command::Optimize(options) => native::optimize::run(options),
        #[cfg(feature = "hip")]
        Command::Hardware { model, ple, json } => hardware::run(model, ple, json),
        #[cfg(feature = "hip")]
        Command::Bench(options) => resident::serve::bench::run(options, supplied),
        #[cfg(feature = "hip")]
        Command::Resident(options) => resident::run(options, supplied),
        #[cfg(feature = "hip")]
        Command::Serve(options) => resident::serve::run(options, supplied),
        Command::ChatTokens { model, ple } => {
            let pack = Model::describe(&model, ple.as_deref())?;
            let encoder = chat::Encoder::for_model(&pack.spec, &pack.inventory.tokenizer)?;
            let mut request = serde_json::from_reader(std::io::stdin().lock())?;
            let prompt = encoder.encode(&mut request)?;
            println!(
                "{}",
                json!({"tokens":prompt.ids,"thinking":prompt.thinking})
            );
            Ok(())
        }
        Command::Verify { model, ple } => {
            let m = Model::open_with_ple(&model, ple.as_deref(), true)?;
            println!(
                "{}",
                json!({"format":if m.is_gguf(){"GGUF"}else{"SPUDPACK"},
                "fingerprint":hex::encode(m.directory_digest),"tensors":m.inventory.tensors.len(),
                "ple":m.ple_encoding()})
            );
            Ok(())
        }
        Command::Plan(options) => plan::run(*options, supplied),
        Command::Tokenize {
            ple,
            model,
            prompt,
            prompt_file,
        } => {
            let prompt = match prompt_file {
                Some(path) => std::fs::read_to_string(path)?,
                None => prompt.expect("clap requires one prompt source"),
            };
            let pack = Model::describe(&model, ple.as_deref())?;
            let assets = &pack.inventory.tokenizer;
            let ids = tokenizer::encode(assets, &prompt)?;
            let mut decoded = Vec::new();
            let prefix = usize::from(
                assets
                    .get("pre")
                    .is_some_and(|v| v == "llama4" || v == "tekken-num3")
                    && assets.get("add_bos_token").is_some_and(|v| v == true),
            );
            for &id in &ids[prefix..] {
                decoded.extend(tokenizer::piece(assets, id)?);
            }
            ensure!(
                decoded == prompt.as_bytes(),
                "tokenization round trip failed"
            );
            println!("{}", json!({"tokens": ids}));
            Ok(())
        }
        Command::Decode {
            ple,
            prompt,
            model,
            tokens,
            generate,
            backend,
            trust_verified,
        } => {
            let pack = Model::open_with_ple(&model, ple.as_deref(), !trust_verified)?;
            let ids = if let Some(p) = prompt {
                tokenizer::encode(&pack.inventory.tokenizer, &p)?
            } else {
                tokens
            };
            decode(pack, ids, generate, backend)
        }
    }
}
