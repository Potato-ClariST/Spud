mod convert;
mod dflash;
use spud_gguf::{inputs, inspection_report};

use anyhow::Result;
use clap::{Parser, Subcommand};
use inputs::{Inputs, Inspection, Plan};
use serde_json::{Value, json};
use spud_format::graph::{MODEL, Role};
use std::collections::BTreeMap;
use std::{fs::File, path::PathBuf};

#[derive(Parser)]
#[command(version, about = "Inspect GGUF checkpoints and convert Qwen4-35B-A3B")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build only a verified Q8_0 .spudple and its .spudple.json receipt.
    BuildPle {
        #[arg(long)]
        ple: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Write a .spud and its hash-linked .spudple companion.
    Convert {
        #[command(flatten)]
        inputs: Inputs,
        #[arg(long)]
        output: PathBuf,
        /// Re-read both staged files and verify every digest before publication.
        #[arg(long)]
        reverify_after_write: bool,
    },
    /// Recompute all tensor and sidecar digests without access to the source.
    Verify {
        #[arg(long)]
        model: PathBuf,
    },
    /// Validate metadata and tensor directories without reading weights.
    Inspect {
        #[command(flatten)]
        inputs: Inputs,
        /// Include tensor offsets and encodings. Unknown families get a directory only.
        #[arg(long)]
        json: bool,
        /// Preflight a local RadixArk DFlash2 config.json. No draft weights are loaded.
        #[arg(long)]
        dflash2_config: Option<PathBuf>,
    },
}

fn inspect(
    plan: Plan,
    json: bool,
    dflash2_config: Option<PathBuf>,
    checks: &mut Inspection,
) -> Result<Option<Value>> {
    use spud_format::{capabilities as caps, layout::Layout};
    let mut weights = Vec::with_capacity(plan.specs.len());
    let mut all = BTreeMap::new();
    let mut experts = BTreeMap::new();
    let mut bytes = 0u64;
    for t in plan.sources.iter().flat_map(|s| &s.entries) {
        let role = plan.specs[&t.name].role;
        weights.push(caps::Weight {
            name: &t.name,
            role,
            dims: &t.dims,
            encoding: t.encoding,
            stored_bytes: Layout::for_tensor(t.encoding, role == Role::Ple)
                .stored_bytes(t.encoding, &t.dims)?,
        });
        *all.entry(t.encoding).or_insert(0usize) += 1;
        if plan.specs[&t.name].role == Role::Expert {
            *experts.entry(t.encoding).or_insert(0usize) += 1;
        }
        bytes += t.bytes;
    }
    // Every selected layout is representable. The optional draft preflight and
    // the static kernel table are independent of source conversion.
    if !plan.spec.is_qwen4() {
        anyhow::ensure!(dflash2_config.is_none(), "draft preflight requires Qwen4");
        let mut result = inspection_report(checks, None);
        result["model"] = json!(plan.spec.family_id);
        result["features"] = json!(plan.features);
        result["tensor_count"] = json!(plan.specs.len());
        result["tensor_bytes"] = json!(bytes);
        result["encodings"] = json!(all);
        result["tensors"] = json!(plan.inventory());
        result["compatibility"]["native_hip"] = json!({"rdna4":{"supported":weights.iter().all(|w|if plan.spec.is_nemochonk() {caps::nemochonk_kind(w).is_ok()} else {caps::dense_kind(w).is_ok()})},"version":caps::VERSION});
        if json {
            return Ok(Some(result));
        }
        println!(
            "{} | {} tensors | {bytes} bytes | direct GGUF only",
            plan.spec.family_id,
            plan.specs.len()
        );
        return Ok(None);
    }
    checks.convertible = true;
    let draft = dflash2_config
        .map(|p| dflash::inspect(&p, &plan.config.tokenizer))
        .transpose()?;
    let status = |r: Result<()>| match r {
        Ok(()) => json!({"supported":true}),
        Err(err) => json!({"supported":false,"reason":format!("{err:#}")}),
    };
    let native = json!({
        "version":caps::VERSION,
        "rdna4": status(caps::check_decoder(&weights,true,false)),
        "rdna4_device_routing":status(caps::check_decoder(&weights,true,true)),
        "mtp":plan.features.mtp.then(||status(caps::check_mtp(&weights))),
        "vision":plan.features.vision.then(||status(weights.iter().filter(|t|t.role==Role::Vision).try_for_each(|t|{
            anyhow::ensure!(caps::vision_encoding(t.encoding),"unsupported vision encoding {:?} for {}",t.encoding,t.name);
            Ok(())
        })))
    });
    if json {
        let mut result = inspection_report(checks, None);
        result["model"] = json!(MODEL);
        result["features"] = json!(plan.features);
        result["tensor_count"] = json!(plan.specs.len());
        result["compatibility"]["native_hip"] = native;
        result["dflash2_preflight"] = json!(draft);
        result["tensor_bytes"] = json!(bytes);
        result["encodings"] = json!(all);
        result["expert_encodings"] = json!(experts);
        result["tensors"] = json!(plan.inventory());
        Ok(Some(result))
    } else {
        println!(
            "{MODEL} | {} tensors | {bytes} encoded bytes | MTP {} | vision {}",
            plan.specs.len(),
            plan.features.mtp,
            plan.features.vision
        );
        println!(
            "Native HIP capability table v{} (hardware and memory unchecked)",
            caps::VERSION
        );
        for key in ["rdna4", "rdna4_device_routing", "mtp", "vision"] {
            if !native[key].is_null() {
                println!(
                    "  {key}: {}",
                    native[key]["reason"].as_str().unwrap_or("supported")
                );
            }
        }
        println!("All tensors: {all:?}");
        println!("Routed decoder experts: {experts:?}");
        if let Some(report) = draft {
            println!(
                "DFlash2 configuration checked, 7 proposals plus anchor. Weights unchecked, execution unavailable."
            );
            if report["mask_label_matches"] != true {
                println!(
                    "Warning: target token 248077 differs from <|MASK|>. Verify the binding before drafting."
                );
            }
        }
        println!("Validated directories only. Payloads and hardware feasibility are unchecked.");
        Ok(None)
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::BuildPle { ple, output } => convert::build_ple(&ple, &output),
        Command::Convert {
            inputs,
            output,
            reverify_after_write,
        } => convert::convert(
            inputs::resolve(inputs, &mut Inspection::default(), false)?,
            &output,
            reverify_after_write,
        ),
        Command::Verify { model } => {
            let mut main = File::open(&model)?;
            let manifest = spud_format::read_manifest(&mut main)?;
            if manifest.required_files()?.is_empty() {
                manifest.verify_main(&mut main)?;
            } else {
                let mut side = File::open(model.with_extension("spudple"))?;
                manifest.verify_contents(&mut main, &mut side)?;
            }
            println!(
                "Verified {} tensors, graph {}",
                manifest.tensors.len(),
                manifest.graph_sha256
            );
            Ok(())
        }
        Command::Inspect {
            inputs,
            json,
            dflash2_config,
        } => {
            let mut checks = Inspection::default();
            let result = inputs::resolve(inputs, &mut checks, json)
                .and_then(|plan| inspect(plan, json, dflash2_config, &mut checks));
            match result {
                Ok(Some(report)) => {
                    serde_json::to_writer(std::io::stdout().lock(), &report)?;
                    println!();
                    Ok(())
                }
                Ok(None) => Ok(()),
                Err(err) => {
                    if json {
                        println!("{}", inspection_report(&checks, Some(&err)));
                    }
                    Err(err)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
