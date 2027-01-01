//! Full GGUF identity is computed from the opened shards, including
//! metadata, alignment bytes and any overridden tensor. There is no cache.
use super::*;
use sha2::{Digest, Sha256};
use spud_format::{
    Source,
    graph::{ROWS, TABLE},
};
use spud_gguf::{
    PleDigests,
    inputs::{self, Inputs, Inspection, Plan},
};

#[cfg(feature = "observe-gguf")]
type Observer<'a> = dyn FnMut(&spud_format::ModelSpec, &Inventory, u64, &[u8]) + 'a;

#[cfg(feature = "observe-gguf")]
mod observe;
#[cfg(feature = "observe-gguf")]
type Filter<'a> = dyn Fn(&spud_format::ModelSpec, &Inventory) -> bool + 'a;

#[cfg(feature = "observe-gguf")]
impl Model {
    pub const OBSERVATION_BYTES: u64 = observe::MAX_BYTES;

    /// Observe only the bytes being hashed for this exact open single
    /// shard. Discard all observations unless this call succeeds. The
    /// observer cannot alter bytes, skip any range or supply a digest.
    pub fn open_observed(
        path: &Path,
        ple: Option<&Path>,
        observer: &mut Observer<'_>,
    ) -> Result<Self> {
        Self::open_observed_if(path, ple, &|_, _| true, observer)
    }

    /// Select the observed pass after metadata validation, before allocating
    /// its transfer queue. A declined observation still hashes the whole file.
    pub fn open_observed_if(
        path: &Path,
        ple: Option<&Path>,
        eligible: &Filter<'_>,
        observer: &mut Observer<'_>,
    ) -> Result<Self> {
        let mut file = inputs::open_read(path)?;
        let mut magic = [0; 4];
        file.read_exact(&mut magic)?;
        file.rewind()?;
        if magic != *b"GGUF" {
            ensure!(ple.is_none(), "--ple is for direct GGUF only");
            return Ok(Pack::from_file(file, path, false)?.map(Main::V2));
        }
        Ok(
            GgufSource::inspect(file, path, ple, false, Some((eligible, observer)))?
                .map(Main::Gguf),
        )
    }
}

fn hash_file(file: &File) -> Result<String> {
    digest(file, file)
}

fn digest(mut file: &File, mut reader: impl Read) -> Result<String> {
    file.rewind()?;
    let len = file.metadata()?.len();
    let digest = spud_format::sha256_stream(&mut reader, len)?;
    ensure!(
        file.metadata()?.len() == len,
        "shard length changed during verification"
    );
    Ok(digest)
}

fn hash_shards(shards: &Shards) -> Result<Vec<String>> {
    let mut hashes = Vec::new();
    for batch in shards.files().chunks(2) {
        std::thread::scope(|scope| -> Result<()> {
            let handles = batch
                .iter()
                .map(|file| {
                    std::thread::Builder::new().spawn_scoped(scope, move || hash_file(file))
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            for worker in handles {
                hashes.push(
                    worker
                        .join()
                        .map_err(|_| anyhow::anyhow!("shard digest worker panicked"))??,
                );
            }
            Ok(())
        })?;
    }
    Ok(hashes)
}

fn fingerprint(hashes: &[String], inv: &Inventory) -> Result<[u8; 32]> {
    let mut sha = Sha256::new();
    sha.update(b"spud/gguf-v1");
    sha.update(serde_json::to_vec(&(
        hashes,
        &inv.graph_sha256,
        &inv.tokenizer,
        &inv.ple_sha256,
        &inv.sources,
    ))?);
    Ok(sha.finalize().into())
}

impl GgufSource {
    pub fn open(path: &Path, ple: Option<&Path>) -> Result<Self> {
        Self::from_file(inputs::open_read(path)?, path, ple, false)
    }
    pub(super) fn from_file(
        file: File,
        path: &Path,
        ple: Option<&Path>,
        describe: bool,
    ) -> Result<Self> {
        Self::inspect(
            file,
            path,
            ple,
            describe,
            #[cfg(feature = "observe-gguf")]
            None,
        )
    }
    fn inspect(
        file: File,
        path: &Path,
        ple: Option<&Path>,
        describe: bool,
        #[cfg(feature = "observe-gguf")] observer: Option<(&Filter<'_>, &mut Observer<'_>)>,
    ) -> Result<Self> {
        let args = Inputs {
            model: path.into(),
            ple: ple.map(Into::into),
            ..Default::default()
        };
        let Plan {
            sources,
            config,
            features,
            specs,
            spec,
            signature,
        } = inputs::resolve_open(args, &mut Inspection::default(), false, Some(file))?;
        spec.validate()?;
        let mut inventory = Inventory {
            model: spec.family_id.clone(),
            graph_sha256: signature,
            ple: config.ple,
            ple_sha256: String::new(),
            required: if spec.ple.is_some() {
                spud_format::requirements(features)
            } else {
                vec![spec.family_id.clone(), "block_le".into()]
            },
            features,
            tokenizer: config.tokenizer,
            sources: Vec::new(),
            tensors: Vec::new(),
        };
        let mut handles = Vec::new();
        let mut labels = Vec::new();
        for (source, s) in sources.into_iter().enumerate() {
            handles.push(s.file);
            if !s.entries.is_empty() {
                labels.push((source, s.label));
            }
            for e in s.entries {
                let role = specs[&e.name].role;
                inventory.tensors.push(Tensor {
                    name: e.name,
                    role,
                    source,
                    encoding: e.encoding,
                    layout: Layout::for_tensor(e.encoding, false),
                    dims: e.dims,
                    offset: e.offset,
                    stored_bytes: e.bytes,
                    sha256: String::new(),
                });
            }
        }
        let shards = Arc::new(Shards::new(handles, &mut inventory.tensors)?);
        // Reader extents refer to physical shards. Exposed tensor provenance
        // indexes only selected sources, just as in published v2 manifests.
        for t in &mut inventory.tensors {
            t.source = labels
                .binary_search_by_key(&t.source, |entry| entry.0)
                .map_err(|_| anyhow::anyhow!("missing selected source"))?;
        }
        let mut companion = None;
        if spec.ple.is_some() {
            let default = path.with_extension("spudple");
            let ple = ple.unwrap_or(&default);
            ensure!(
                ple.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("spudple")),
                "use spud-pack build-ple for a raw PLE"
            );
            let pages = inputs::open_read(ple).context("opening Qwen4 --ple <file.spudple>. In Spud Console choose the matching Engram file or use Build PLE. Keep any .spudple.json receipt with the file.")?;
            let proof = PleDigests::read(ple)?;
            let dims = vec![128, ROWS];
            let stored_bytes = Layout::Ple4096.stored_bytes(Encoding::Q8_0, &dims)?;
            ensure!(
                pages.metadata()?.len() == stored_bytes,
                "wrong Q8_0 .spudple length"
            );
            inventory.tensors.push(Tensor {
                name: TABLE.into(),
                role: Role::Ple,
                source: labels.len(),
                encoding: Encoding::Q8_0,
                layout: Layout::Ple4096,
                dims,
                offset: 0,
                stored_bytes,
                sha256: proof.tensor,
            });
            inventory.ple_sha256 = proof.pages;
            companion = Some((pages, proof.source));
        }
        Inventory::validate_tensors(&spec, &inventory.tensors)?;
        if describe {
            return Ok(Self::new(inventory, [0; 32], shards, None, spec));
        }
        let started = std::time::Instant::now();
        let mut ordinary = || {
            std::thread::scope(|scope| -> Result<_> {
                let side = std::thread::Builder::new().spawn_scoped(scope, || {
                    let Some((pages, _)) = &mut companion else {
                        return Ok(());
                    };
                    crate::pages::verify(pages, |reader| {
                        spud_format::verify_ple(reader, &inventory.tensors, &inventory.ple_sha256)
                    })
                })?;
                let hashes = hash_shards(&shards);
                side.join()
                    .map_err(|_| anyhow::anyhow!("PLE digest worker panicked"))??;
                hashes
            })
        };
        #[cfg(feature = "observe-gguf")]
        let hashes = if let (Some((eligible, sink)), [file], true) =
            (observer, shards.files(), spec.ple.is_none())
            && eligible(&spec, &inventory)
        {
            // Only a single shard without an external sidecar has a direct
            // byte-for-byte correspondence with the logical address space.
            vec![observe::read(file, |at, bytes| {
                sink(&spec, &inventory, at, bytes)
            })?]
        } else {
            ordinary()?
        };
        #[cfg(not(feature = "observe-gguf"))]
        let hashes = ordinary()?;
        for (idx, label) in labels {
            inventory.sources.push(Source {
                label,
                sha256: hashes[idx].clone(),
            });
        }
        let pages = companion.map(|(pages, sha256)| {
            inventory.sources.push(Source {
                label: "ple".into(),
                sha256,
            });
            pages
        });
        let digest = fingerprint(&hashes, &inventory)?;
        eprintln!(
            "GGUF verification {}",
            serde_json::json!({"verify_s":started.elapsed().as_secs_f64(),"shards":hashes.len(),"fingerprint":hex::encode(digest)})
        );
        Ok(Self::new(inventory, digest, shards, pages, spec))
    }
}
