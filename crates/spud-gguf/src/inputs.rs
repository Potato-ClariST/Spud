pub use crate::model::Config;
use crate::{
    gguf::{self, Directory, Entry, Metadata},
    model,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use spud_format::graph::{Features, Role, Spec};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Seek,
    path::{Path, PathBuf},
};

#[derive(Default)]
#[cfg_attr(feature = "clap", derive(clap::Args))]
pub struct Inputs {
    /// Any shard of the main GGUF. The metadata shard identifies its architecture.
    #[cfg_attr(feature = "clap", arg(long))]
    pub model: PathBuf,
    /// Supply remaining model shards explicitly instead of filename discovery.
    #[cfg_attr(feature = "clap", arg(long))]
    pub shard: Vec<PathBuf>,
    /// Single-table GGUF or .gguf_file overriding the embedded PLE.
    #[cfg_attr(feature = "clap", arg(long))]
    pub ple: Option<PathBuf>,
    /// Standalone GGUF containing the complete native MTP head.
    #[cfg_attr(feature = "clap", arg(long))]
    pub mtp: Option<PathBuf>,
    /// Standalone Qwen4 vision projector GGUF.
    #[cfg_attr(feature = "clap", arg(long))]
    pub mmproj: Option<PathBuf>,
}

#[derive(Debug)]
struct Split {
    index: u64,
    count: u64,
    total: u64,
}

fn split(meta: &Metadata, tensors: usize) -> Result<Split> {
    let number = |key: &str, default| match meta.get(key) {
        Some(v) => v.as_u64().with_context(|| format!("invalid {key}")),
        None => Ok(default),
    };
    let count = number("split.count", 1)?;
    let index = number("split.no", if count == 1 { 0 } else { u64::MAX })?;
    let total = number(
        "split.tensors.count",
        if count == 1 { tensors as u64 } else { u64::MAX },
    )?;
    ensure!(
        (1..=gguf::MAX_TENSORS).contains(&count) && index < count,
        "invalid split.no {index} for split.count {count}"
    );
    ensure!(
        total <= gguf::MAX_TENSORS && total >= tensors as u64,
        "missing or inconsistent split.tensors.count"
    );
    Ok(Split {
        index,
        count,
        total,
    })
}

struct Part {
    file: File,
    dir: Directory,
    split: Split,
}

pub fn open_read(path: &Path) -> std::io::Result<File> {
    let mut options = File::options();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1); // Permit readers only throughout validation and conversion.
    }
    options.open(path)
}

fn open(path: &Path, check: impl FnOnce(&Metadata) -> Result<()>) -> Result<Part> {
    let mut budget = gguf::MAX_ITEMS;
    read_part(
        path,
        &mut budget,
        open_read(path).with_context(|| format!("cannot open {}", path.display()))?,
        check,
    )
}

fn read_part(
    path: &Path,
    budget: &mut u64,
    mut file: File,
    check_metadata: impl FnOnce(&Metadata) -> Result<()>,
) -> Result<Part> {
    file.rewind()?;
    let length = file.metadata()?.len();
    let dir = gguf::read_budgeted(
        std::io::BufReader::new(&mut file),
        length,
        budget,
        check_metadata,
    )
    .with_context(|| format!("reading {}", path.display()))?;
    if let Some(version) = dir.meta.get("general.quantization_version") {
        ensure!(
            version == 2,
            "unsupported GGUF quantization version {version}"
        );
    }
    let split = split(&dir.meta, dir.entries.len())?;
    Ok(Part { file, dir, split })
}

// Names locate candidates only. The split fields determine order and completeness.
fn siblings(model: &Path, count: u64) -> Result<Vec<PathBuf>> {
    let stem = model
        .file_stem()
        .and_then(|s| s.to_str())
        .context("use --shard for nonstandard split names")?;
    let (prefix, count_str) = stem
        .rsplit_once("-of-")
        .context("use --shard for nonstandard split names")?;
    let (prefix, index_str) = prefix
        .rsplit_once('-')
        .context("use --shard for nonstandard split names")?;
    ensure!(
        count_str.parse::<u64>().ok() == Some(count)
            && index_str.parse::<u64>().is_ok()
            && index_str.len() <= 20,
        "split filename disagrees with metadata, use --shard"
    );
    let extension = model
        .extension()
        .and_then(|s| s.to_str())
        .context("missing shard extension")?;
    let mut paths = Vec::new();
    for i in 1..=count {
        let path = model.with_file_name(format!(
            "{prefix}-{i:0width$}-of-{count_str}.{extension}",
            width = index_str.len()
        ));
        if path != model && path.try_exists()? {
            paths.push(path);
        }
    }
    Ok(paths)
}

pub struct Source {
    pub label: String,
    pub file: File,
    pub entries: Vec<Entry>,
}

pub struct Plan {
    pub sources: Vec<Source>,
    pub config: Config,
    pub spec: spud_format::ModelSpec,
    pub signature: String,
    pub features: Features,
    pub specs: BTreeMap<String, Spec>,
}

#[derive(Serialize)]
pub struct Row<'a> {
    name: &'a str,
    role: Role,
    source: &'a str,
    dims: &'a [u64],
    encoding: spud_format::layout::Encoding,
    offset: u64,
    bytes: u64,
}

impl Plan {
    pub fn inventory(&self) -> Vec<Row<'_>> {
        self.sources
            .iter()
            .flat_map(|source| {
                source.entries.iter().map(|t| Row {
                    name: &t.name,
                    role: self.specs[&t.name].role,
                    source: &source.label,
                    dims: &t.dims,
                    encoding: t.encoding,
                    offset: t.offset,
                    bytes: t.bytes,
                })
            })
            .collect()
    }
}

fn validate_group<'a>(
    items: impl Iterator<Item = &'a Entry>,
    specs: &BTreeMap<String, Spec>,
    role: Option<Role>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    for entry in items {
        let name = &entry.name;
        ensure!(seen.insert(name), "duplicate tensor {name}");
        let spec = specs
            .get(name)
            .with_context(|| format!("unknown tensor or unsupported graph role {name}"))?;
        ensure!(
            role.is_none_or(|r| r == spec.role),
            "unexpected tensor {name} in {role:?} input"
        );
        ensure!(
            spec.dims == entry.dims,
            "{name}: expected {:?}, found {:?}",
            spec.dims,
            entry.dims
        );
    }
    for (name, spec) in specs {
        if role.is_none_or(|r| r == spec.role) {
            ensure!(
                seen.contains(name),
                "missing required {:?} tensor {name}",
                spec.role
            );
        }
    }
    Ok(())
}

mod directory;
mod nemochonk;
mod qwen4;
mod transformer;

mod unsupported;
pub use unsupported::UnsupportedArchitecture;

/// Updated as the existing reader reaches each check. In particular, a readable
/// root metadata table does not imply a usable tensor directory or graph.
#[derive(Default)]
pub struct Inspection {
    pub metadata_readable: bool,
    pub architecture: Option<String>,
    pub architecture_truncated: bool,
    pub directory: Option<serde_json::Value>,
    pub resources: Option<serde_json::Value>,
    pub graph_validated: bool,
    pub convertible: bool,
}

type Importer = fn(BTreeMap<u64, Part>, Inputs, &mut Inspection, bool) -> Result<Plan>;

fn select_importer(
    meta: &Metadata,
    args: &Inputs,
    checks: &mut Inspection,
) -> Result<Option<Importer>> {
    // Secondary shards can omit the architecture. Never infer it from
    // their filenames or from an auxiliary projector, PLE or MTP file.
    if meta.get("split.no").is_some_and(|index| index != 0) {
        return Ok(None);
    }
    let architecture = meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    checks.metadata_readable = true;
    // A metadata string can be 16 MiB. Keep only a bounded display value for
    // JSON and stderr, which both escape it. Select using the original below.
    let cut = architecture
        .and_then(|s| s.char_indices().nth(128))
        .map(|(i, _)| i);
    checks.architecture_truncated = cut.is_some();
    checks.architecture = architecture.map(|s| match cut {
        Some(i) => format!("{}… [truncated]", &s[..i]),
        None => s.to_owned(),
    });
    checks.resources = None;
    match architecture {
        Some(model::ARCHITECTURE) => {
            checks.resources = Some(qwen4::resources(args, None));
            Ok(Some(qwen4::assemble))
        }
        Some(spud_format::families::muse::ARCH) => Ok(Some(transformer::assemble)),
        Some(spud_format::families::nemochonk::ARCH) => Ok(Some(nemochonk::assemble)),
        _ => Err(UnsupportedArchitecture(checks.architecture.clone()).into()),
    }
}

/// Standalone page builder input. The raw GGUF may retain the parent split metadata.
pub fn raw_ple(path: &Path) -> Result<(File, Entry)> {
    let mut part = open(path, |_| Ok(()))?;
    let specs = spud_format::graph::graph(Features {
        mtp: false,
        vision: false,
    });
    validate_group(part.dir.entries.iter(), &specs, Some(Role::Ple))?;
    let entry = part.dir.entries.pop().context("missing PLE")?;
    ensure!(
        entry.encoding == spud_format::layout::Encoding::Q8_0,
        "expected raw Q8_0 PLE"
    );
    Ok((part.file, entry))
}

pub fn resolve(args: Inputs, checks: &mut Inspection, inspect_json: bool) -> Result<Plan> {
    resolve_open(args, checks, inspect_json, None)
}

/// Direct mode keeps the already identified file open and requires complete
/// main shards. The optional PLE is a paged companion, never a raw override.
pub fn resolve_open(
    mut args: Inputs,
    checks: &mut Inspection,
    inspect_json: bool,
    mut first: Option<File>,
) -> Result<Plan> {
    let direct = first.is_some();
    let paths = std::mem::take(&mut args.shard);
    let mut importer = None;
    let mut unsupported = None;
    let mut parts = BTreeMap::new();
    let mut budget = gguf::MAX_ITEMS;
    let result = collect_shards(&args.model, paths, &mut parts, |path| {
        let file = match first.take() {
            Some(file) => file,
            None => open_read(path).with_context(|| format!("cannot open {}", path.display()))?,
        };
        read_part(path, &mut budget, file, |meta| {
            if unsupported.is_none() {
                match select_importer(meta, &args, checks) {
                    Ok(Some(selected)) => importer = Some(selected),
                    Ok(None) => {}
                    // Only JSON inspection may finish reading a rejected family's
                    // main directories. Its importer error always wins, even if
                    // the tensor directory is truncated or another shard is bad.
                    Err(err)
                        if inspect_json
                            && checks.architecture.is_some()
                            && err.is::<UnsupportedArchitecture>() =>
                    {
                        unsupported = Some(err.context(format!("reading {}", path.display())));
                    }
                    Err(err) => return Err(err),
                }
            }
            Ok(())
        })
    });
    if let Some(error) = unsupported {
        checks.directory = Some(directory::report(&parts, result));
        return Err(error);
    }
    result?;
    let import = importer.context("missing metadata shard split.no=0")?;
    if direct {
        directory::complete(&parts)?;
    }
    if inspect_json
        && matches!(
            checks.architecture.as_deref(),
            Some(spud_format::families::muse::ARCH | spud_format::families::nemochonk::ARCH)
        )
    {
        let mut directory = directory::report(&parts, Ok(()));
        if directory["valid"] == true {
            for (shard, part) in directory["shards"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .zip(parts.values())
            {
                shard["metadata"] = serde_json::json!(part.dir.meta);
            }
        }
        checks.directory = Some(directory);
    }
    let plan = import(parts, args, checks, direct)?;
    debug_assert_eq!(
        checks.architecture.as_deref(),
        Some(plan.config.architecture)
    );
    checks.graph_validated = true;
    Ok(plan)
}

fn collect_shards(
    model: &Path,
    mut paths: Vec<PathBuf>,
    parts: &mut BTreeMap<u64, Part>,
    mut open_model: impl FnMut(&Path) -> Result<Part>,
) -> Result<()> {
    let first = open_model(model)?;
    let Split { count, total, .. } = first.split;
    parts.insert(first.split.index, first);
    if paths.is_empty() && count > 1 {
        paths = siblings(model, count)?;
    }
    ensure!(
        paths.len() < count as usize,
        "too many shards supplied for split.count {count}"
    );
    let mut directory_bytes = 0;
    for path in paths {
        let mut part = open_model(&path)?;
        directory_bytes += part.file.stream_position()?;
        ensure!(
            directory_bytes <= 64 << 20,
            "combined additional shard directories exceed 64 MiB"
        );
        let s = &part.split;
        ensure!(
            s.count == count && s.total == total,
            "inconsistent split.count or split.tensors.count in {}",
            path.display()
        );
        ensure!(
            !parts.contains_key(&s.index),
            "duplicate shard index {}",
            s.index
        );
        parts.insert(s.index, part);
    }
    Ok(())
}

struct Inventory<'a> {
    names: BTreeSet<&'a str>,
    missing: Vec<u64>,
    total: u64,
}

fn inventory(parts: &BTreeMap<u64, Part>) -> Result<Inventory<'_>> {
    let root = parts.get(&0).context("missing metadata shard split.no=0")?;
    let Split { count, total, .. } = root.split;
    let mut nt = 0u64;
    let mut names = BTreeSet::new();
    for part in parts.values() {
        nt += part.dir.entries.len() as u64;
        ensure!(nt <= total, "more tensors than split.tensors.count");
        for e in &part.dir.entries {
            ensure!(
                names.insert(e.name.as_str()),
                "duplicate tensor {} across shards",
                e.name
            );
        }
        if part.split.index != 0 {
            for (key, value) in &part.dir.meta {
                if !key.starts_with("split.")
                    && let Some(reference) = root.dir.meta.get(key)
                {
                    ensure!(
                        reference == value,
                        "inconsistent metadata {key} in shard {}",
                        part.split.index
                    );
                }
            }
        }
    }
    let missing: Vec<_> = (0..count).filter(|n| !parts.contains_key(n)).collect();
    Ok(Inventory {
        names,
        missing,
        total,
    })
}

#[cfg(test)]
mod tests;
