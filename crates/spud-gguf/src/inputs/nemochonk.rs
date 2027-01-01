//! Multi-shard direct GGUF assembly for NemoChonk. No full-file copies.
use super::*;
use spud_format::families::{
    FamilySchema,
    nemochonk::{self, NemoChonk},
    transformer::Metadata,
};

pub(super) fn assemble(
    mut parts: BTreeMap<u64, Part>,
    args: Inputs,
    checks: &mut Inspection,
    direct: bool,
) -> Result<Plan> {
    ensure!(
        args.ple.is_none() && args.mmproj.is_none(),
        "NemoChonk text uses no PLE or mmproj"
    );
    ensure!(
        args.mtp.is_none(),
        "NemoChonk MTP draft loading is scheduled for Round 5B"
    );
    if !direct {
        super::directory::complete(&parts)?;
    }
    let meta = &mut parts.get_mut(&0).context("missing root shard")?.dir.meta;
    let spec = nemochonk::spec(Metadata(meta, nemochonk::ARCH))?;
    let tokenizer = model::tokenizer(meta);
    ensure!(
        tokenizer.get("model").is_some_and(|v| v == "gpt2")
            && tokenizer.get("pre").is_some_and(|v| v == "tekken-num3"),
        "expected gpt2/tekken-num3 tokenizer for NemoChonk"
    );
    ensure!(
        tokenizer
            .get("chat_template")
            .and_then(|t| t.as_str())
            .is_some_and(|s| !s.is_empty() && s.len() <= 262144),
        "missing or oversized chat_template"
    );
    let array = |key: &str| {
        tokenizer
            .get(key)
            .and_then(|v| v.as_array())
            .with_context(|| format!("missing {key}"))
    };
    let vocab = array("tokens")?;
    let types = array("token_type")?;
    ensure!(
        types.len() == vocab.len()
            && vocab.len() == spec.vocab_size
            && vocab
                .iter()
                .all(|s| s.as_str().is_some_and(|v| !v.is_empty()))
            && types.iter().all(|t| t.as_u64().is_some())
            && !array("merges")?.is_empty(),
        "invalid NemoChonk BPE assets"
    );
    for (id, piece) in nemochonk::SPECIAL_TOKEN_PIECES {
        ensure!(
            matches!(types[id as usize].as_u64(), Some(3 | 4)),
            "invalid control token type for id {id} ({piece})"
        );
    }
    let specs = NemoChonk.tensors(&spec)?;
    let sources = parts
        .into_iter()
        .map(|(index, p)| Source {
            label: format!("model-{index}"),
            file: p.file,
            entries: p.dir.entries,
        })
        .collect::<Vec<_>>();
    validate_group(sources.iter().flat_map(|s| &s.entries), &specs, None)?;
    for e in sources.iter().flat_map(|s| &s.entries) {
        let w = spud_format::capabilities::Weight {
            name: &e.name,
            role: specs[&e.name].role,
            encoding: e.encoding,
            dims: &e.dims,
            stored_bytes: e.bytes,
        };
        spud_format::capabilities::nemochonk_kind(&w)?;
    }
    checks.resources = Some(serde_json::json!({}));
    Ok(Plan {
        signature: nemochonk::signature(&spec)?,
        sources,
        specs,
        spec,
        features: Features {
            mtp: false,
            vision: false,
        },
        config: Config {
            architecture: nemochonk::ARCH,
            mtp: false,
            tokenizer,
            ple: None,
        },
    })
}
