//! Qwen4 v1 asset selection and complete graph validation.
use super::{Inputs, Inspection, Inventory, Part, Plan, Source, inventory, open, validate_group};
use crate::model;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use spud_format::graph::{Features, Role, TABLE, graph};
use std::collections::BTreeMap;

const MTP_PREFIX: &str = "blk.40.";

// Describe where a role is selected from, even if validation subsequently
// rejects its tensors. Only graph_validated certifies the complete inputs.
pub(super) fn resources(args: &Inputs, base: Option<&Inventory<'_>>) -> Value {
    let resource = |required: bool, external: bool, embedded: Option<bool>| {
        let source = match (external, embedded) {
            (true, _) => "external",
            (_, None) => "unchecked",
            (_, Some(true)) => "embedded",
            (_, Some(false)) if required => "missing",
            _ => "absent",
        };
        json!({"required":required, "source":source})
    };
    json!({
        "ple": resource(true, args.ple.is_some(), base.map(|b| b.names.contains(TABLE))),
        "mtp": resource(false, args.mtp.is_some(), base.map(|b| b.names.iter().any(|n| n.starts_with(MTP_PREFIX)))),
        "mmproj": resource(false, args.mmproj.is_some(), base.map(has_vision))
    })
}

fn has_vision(base: &Inventory<'_>) -> bool {
    base.names
        .iter()
        .any(|k| k.starts_with("v.") || k.starts_with("mm."))
}

pub(super) fn validate_parts(base: &Inventory<'_>, has_ple: bool) -> Result<()> {
    // The inventory already rejected duplicate tensor names.
    let nt = base.names.len() as u64;
    let total = base.total;
    let missing = &base.missing;
    let replace_missing =
        missing.len() == 1 && has_ple && !base.names.contains(TABLE) && nt + 1 == total;
    ensure!(
        missing.is_empty() || replace_missing,
        "missing shard indices {missing:?} ({nt}/{total} tensors), only a single PLE-only shard can be replaced with --ple"
    );
    ensure!(
        replace_missing || nt == total,
        "found {nt} tensors, split.tensors.count declares {total}"
    );
    Ok(())
}

pub(super) fn assemble(
    mut parts: BTreeMap<u64, Part>,
    args: Inputs,
    checks: &mut Inspection,
    paged: bool,
) -> Result<Plan> {
    let mut args = args;
    if paged && args.ple.is_none() {
        args.ple = Some(args.model.with_extension("spudple"));
    }
    let base = inventory(&parts)?;
    checks.resources = Some(resources(&args, Some(&base)));
    validate_parts(&base, args.ple.is_some())?;
    let embedded_vision = has_vision(&base);
    let Inputs {
        ple,
        mtp,
        mmproj: vision,
        ..
    } = args;
    let config = model::config(&mut parts.get_mut(&0).unwrap().dir.meta)?;
    let base_features = Features {
        mtp: config.mtp,
        vision: embedded_vision,
    };
    let features = Features {
        mtp: config.mtp || mtp.is_some(),
        vision: embedded_vision || vision.is_some(),
    };
    let mut specs = graph(features);
    let mut sources = Vec::new();
    for (index, part) in parts {
        sources.push(Source {
            label: format!("model-{index}"),
            file: part.file,
            entries: part.dir.entries,
        });
    }
    // Check the base graph before removing overridden groups. A missing shard
    // cannot be disguised by providing additional MTP or projector tensors.
    let mut base = graph(base_features);
    if ple.is_some()
        && !sources
            .iter()
            .any(|s| s.entries.iter().any(|t| t.name == TABLE))
    {
        base.remove(TABLE);
    }
    validate_group(sources.iter().flat_map(|s| &s.entries), &base, None)?;
    if paged {
        specs.remove(TABLE);
        for source in &mut sources {
            source.entries.retain(|e| e.name != TABLE);
        }
    }
    for (path, role, label) in [
        (ple.filter(|_| !paged), Role::Ple, "ple"),
        (mtp, Role::Mtp, "mtp"),
        (vision, Role::Vision, "mmproj"),
    ] {
        let Some(path) = path else { continue };
        let mut external = open(&path, |_| Ok(()))?;
        if role != Role::Ple {
            ensure!(
                external.split.count == 1
                    && external.split.total == external.dir.entries.len() as u64,
                "expected a complete standalone --{label} file"
            );
        }
        match role {
            Role::Vision => model::projector(&external.dir.meta)?,
            Role::Mtp => {
                if let Some(arch) = external.dir.meta.get("general.architecture") {
                    ensure!(
                        arch == model::ARCHITECTURE,
                        "incompatible external MTP architecture"
                    );
                }
                for t in &mut external.dir.entries {
                    if let Some(suffix) = t.name.strip_prefix("blk.0.") {
                        t.name = format!("{MTP_PREFIX}{suffix}");
                    }
                }
            }
            Role::Ple => {}
            _ => bail!("unsupported side input"),
        }
        // An isolated PLE can carry an old model-wide split.tensors.count.
        // Never use a side input to establish the decoder's shard total.
        validate_group(external.dir.entries.iter(), &specs, Some(role))
            .with_context(|| format!("invalid --{label}"))?;
        for source in &mut sources {
            source.entries.retain(|e| specs[&e.name].role != role);
        }
        sources.push(Source {
            label: label.into(),
            file: external.file,
            entries: external.dir.entries,
        });
    }
    if !paged {
        sources.retain(|s| !s.entries.is_empty());
    }
    validate_group(sources.iter().flat_map(|s| &s.entries), &specs, None)?;
    Ok(Plan {
        signature: spud_format::graph_signature(
            features,
            config.ple.as_ref().context("missing PLE metadata")?,
        )?,
        sources,
        config,
        spec: spud_format::families::qwen4::spec(features),
        features,
        specs,
    })
}
