//! Text-only GGUF family. No companion discovery or conversion.
use super::*;
use spud_format::families::{
    FamilySchema, muse,
    transformer::{self, Metadata, Transformer},
};

pub(super) fn assemble(
    mut parts: BTreeMap<u64, Part>,
    args: Inputs,
    checks: &mut Inspection,
    direct: bool,
) -> Result<Plan> {
    ensure!(
        args.ple.is_none() && args.mtp.is_none() && args.mmproj.is_none(),
        "Dense text needs no PLE, MTP or vision files"
    );
    if !direct {
        super::directory::complete(&parts)?;
    }
    let meta = &mut parts.get_mut(&0).context("missing root shard")?.dir.meta;
    let architecture = muse::ARCH;
    ensure!(
        checks.architecture.as_deref() == Some(architecture),
        "unknown transformer"
    );
    let spec = muse::spec(Metadata(meta, architecture))?;
    let tokenizer = model::tokenizer(meta);
    muse::validate_assets(&tokenizer)?;
    ensure!(
        tokenizer
            .get("chat_template")
            .and_then(|t| t.as_str())
            .is_some_and(|s| !s.is_empty() && s.len() <= 262144)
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
            && vocab
                .iter()
                .all(|s| s.as_str().is_some_and(|v| !v.is_empty()))
            && types.iter().all(|t| t.as_u64().is_some())
            && !array("merges")?.is_empty(),
        "invalid BPE assets"
    );
    let ids = spec.special_tokens;
    for id in [ids.start, ids.end, ids.eos, ids.bos.context("missing BOS")?] {
        ensure!(
            matches!(types[id as usize].as_u64(), Some(3 | 4)),
            "invalid control token type"
        );
    }
    let specs = Transformer.tensors(&spec)?;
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
        ensure!(
            if e.dims.len() == 1 {
                e.encoding == spud_format::layout::Encoding::F32
            } else {
                spud_format::capabilities::dense_type(e.encoding).is_some()
            },
            "unsupported encoding {:?} for {}",
            e.encoding,
            e.name
        );
    }
    checks.resources = Some(serde_json::json!({}));
    Ok(Plan {
        signature: transformer::signature(&spec)?,
        sources,
        specs,
        spec,
        features: Features {
            mtp: false,
            vision: false,
        },
        config: Config {
            architecture,
            mtp: false,
            tokenizer,
            ple: None,
        },
    })
}
