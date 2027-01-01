use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use spud_format::{
    Manifest, Source, Tensor, encode, finish,
    graph::{MODEL, Role},
    layout::{Layout, PAGE},
    page, requirements, verify,
};
use spud_gguf::inputs::Plan;
use std::{
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

struct Hashed<'a> {
    file: &'a mut File,
    digest: Sha256,
}

impl Read for Hashed<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(buf)?;
        self.digest.update(&buf[..n]);
        Ok(n)
    }
}

fn write(plan: Plan, pack: &mut File, ple: &mut File) -> Result<()> {
    let Plan {
        sources,
        config,
        features,
        specs,
        signature,
        ..
    } = plan;
    let table = config.ple.context("Qwen4 conversion requires PLE")?;
    let mut manifest = Manifest {
        model: MODEL.into(),
        converter: env!("CARGO_PKG_VERSION").into(),
        features,
        required: requirements(features),
        graph_sha256: signature,
        sources: Vec::new(),
        ple: Some(table),
        spec: None,
        ple_sha256: String::new(),
        tokenizer: config.tokenizer,
        tensors: Vec::new(),
    };
    pack.write_all(&[0u8; PAGE])?;
    for (index, mut source) in sources.into_iter().enumerate() {
        eprintln!(
            "Encoding {} ({} tensors)",
            source.label,
            source.entries.len()
        );
        source.file.rewind()?;
        let mut input = Hashed {
            file: &mut source.file,
            digest: Sha256::new(),
        };
        for e in source.entries {
            // Hash metadata, ignored tensors and alignment gaps in source order.
            let gap = e
                .offset
                .checked_sub(input.file.stream_position()?)
                .context("unsorted source entries")?;
            ensure!(
                io::copy(&mut (&mut input).take(gap), &mut io::sink())? == gap,
                "short source before {}",
                e.name
            );
            let role = specs[&e.name].role;
            let layout = Layout::for_tensor(e.encoding, role == Role::Ple);
            let offset = if role == Role::Ple {
                0
            } else {
                page(pack.stream_position()?)?
            };
            let mut tensor = Tensor {
                name: e.name,
                role,
                encoding: e.encoding,
                layout,
                source: index,
                offset,
                stored_bytes: layout.stored_bytes(e.encoding, &e.dims)?,
                dims: e.dims,
                sha256: String::new(),
            };
            if role == Role::Ple {
                manifest.ple_sha256 =
                    encode(&mut tensor, &mut input, ple)?.context("missing PLE digest")?;
            } else {
                pack.seek(SeekFrom::Start(offset))?;
                encode(&mut tensor, &mut input, pack)?;
            }
            manifest.tensors.push(tensor);
        }
        io::copy(&mut input, &mut io::sink())?;
        manifest.sources.push(Source {
            label: source.label,
            sha256: hex::encode(input.digest.finalize()),
        });
    }
    finish(pack, &manifest)?;
    pack.sync_all()?;
    ple.sync_all()?;
    Ok(())
}

struct Temporary(PathBuf, bool);
impl Temporary {
    fn create(dest: &Path) -> Result<(Self, File)> {
        let mut path = dest.as_os_str().to_owned();
        path.push(format!(".{}.partial", std::process::id()));
        let file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok((Self(path.into(), true), file))
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        if self.1 {
            let _ = fs::remove_file(&self.0);
        }
    }
}

#[cfg(windows)]
fn wide(path: &Path) -> io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt;
    let absolute = std::path::absolute(path)?;
    let path = absolute.as_os_str().encode_wide().collect::<Vec<_>>();
    if path.contains(&0) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let prefix = |s: &str| s.encode_utf16().collect::<Vec<_>>();
    let mut result = if path.starts_with(&prefix(r"\\?\")) || path.starts_with(&prefix(r"\\.\")) {
        path
    } else if path.starts_with(&prefix(r"\\")) {
        let mut unc = prefix(r"\\?\UNC\");
        unc.extend_from_slice(&path[2..]);
        unc
    } else {
        let mut local = prefix(r"\\?\");
        local.extend(path);
        local
    };
    result.push(0);
    Ok(result)
}

#[cfg(windows)]
fn retry_sharing(mut operation: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    for ms in [15, 30, 60, 120, 240, 400, 600] {
        match operation() {
            Err(e) if matches!(e.raw_os_error(), Some(32 | 33)) => {
                std::thread::sleep(std::time::Duration::from_millis(ms))
            }
            other => return other,
        }
    }
    operation()
}

// MoveFileW is a no-replace move. Retry only transient sharing and lock violations.
#[cfg(windows)]
fn publish_one(from: &Path, to: &Path) -> io::Result<()> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileW(from: *const u16, to: *const u16) -> i32;
    }
    let (src, dst) = (wide(from)?, wide(to)?);
    retry_sharing(|| {
        // SAFETY: both buffers are terminated and live for the full call.
        if unsafe { MoveFileW(src.as_ptr(), dst.as_ptr()) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    })
}

#[cfg(not(windows))]
fn publish_one(from: &Path, to: &Path) -> io::Result<()> {
    // std::fs::rename on Unix would overwrite an existing name.
    fs::hard_link(from, to)?;
    if let Err(e) = fs::remove_file(from) {
        let _ = fs::remove_file(to);
        return Err(e);
    }
    Ok(())
}

fn publish(pack: &Temporary, side: &Temporary, output: &Path, companion: &Path) -> Result<()> {
    publish_with(pack, side, output, companion, publish_one)
}

fn publish_with(
    pack: &Temporary,
    side: &Temporary,
    output: &Path,
    companion: &Path,
    mut rename: impl FnMut(&Path, &Path) -> io::Result<()>,
) -> Result<()> {
    let recover = || {
        format!(
            "recover completed files from {} and {}",
            pack.0.display(),
            side.0.display()
        )
    };
    rename(&side.0, companion).with_context(|| format!("cannot publish sidecar, {}", recover()))?;
    if let Err(e) = rename(&pack.0, output) {
        if let Err(rollback) = rename(companion, &side.0) {
            return Err(e).with_context(||format!(
                "cannot publish pack, rollback failed ({rollback}), recover completed files from {} and {}",
                pack.0.display(),companion.display()));
        }
        return Err(e).with_context(|| format!("cannot publish pack, {}", recover()));
    }
    Ok(())
}

pub fn convert(plan: Plan, output: &Path, reverify_after_write: bool) -> Result<()> {
    ensure!(
        output.extension().is_some_and(|s| s == "spud"),
        "expected a .spud output"
    );
    ensure!(
        plan.spec.is_qwen4(),
        "direct-only family, conversion unavailable"
    );
    let companion = output.with_extension("spudple");
    ensure!(
        !output.try_exists()? && !companion.try_exists()?,
        "refusing to replace an existing pack or sidecar"
    );
    let (mut main_tmp, mut pack) = Temporary::create(output)?;
    let (mut side_tmp, mut side) = Temporary::create(&companion)?;
    write(plan, &mut pack, &mut side)?;
    let manifest = if reverify_after_write {
        eprintln!("Verifying every source tensor and the PLE page digest");
        verify(&mut pack, &mut side)?
    } else {
        let manifest = spud_format::read_manifest(&mut pack)?;
        let expected = manifest
            .tensors
            .iter()
            .find(|t| t.role == Role::Ple)
            .context("missing sidecar")?
            .stored_bytes;
        ensure!(
            side.metadata()?.len() == expected,
            "wrong staged sidecar length"
        );
        manifest
    };
    drop((pack, side));
    // After validation, retain completed files on publication failure. Drop
    // must never remove a file recreated at a formerly temporary name.
    main_tmp.1 = false;
    side_tmp.1 = false;
    publish(&main_tmp, &side_tmp, output, &companion)?;
    println!(
        "{} and published {} tensors, graph {}",
        if reverify_after_write {
            "Verified"
        } else {
            "Encoded"
        },
        manifest.tensors.len(),
        manifest.graph_sha256
    );
    Ok(())
}

/// Write and verify just the Q8_0 pages and a digest receipt. No decoder
/// input is opened, staged, or rewritten.
pub fn build_ple(raw: &Path, output: &Path) -> Result<()> {
    ensure!(
        output.extension().is_some_and(|s| s == "spudple"),
        "expected a .spudple output"
    );
    let receipt = output.with_extension("spudple.json");
    ensure!(
        !output.try_exists()? && !receipt.try_exists()?,
        "refusing to replace existing PLE or receipt"
    );
    let (mut file, entry) = spud_gguf::inputs::raw_ple(raw)?;
    let mut t = Tensor {
        name: entry.name,
        role: Role::Ple,
        encoding: entry.encoding,
        layout: Layout::Ple4096,
        source: 0,
        offset: 0,
        stored_bytes: Layout::Ple4096.stored_bytes(entry.encoding, &entry.dims)?,
        dims: entry.dims,
        sha256: String::new(),
    };
    let (mut staged, mut pages) = Temporary::create(output)?;
    file.rewind()?;
    let mut input = Hashed {
        file: &mut file,
        digest: Sha256::new(),
    };
    ensure!(io::copy(&mut (&mut input).take(entry.offset), &mut io::sink())? == entry.offset);
    let digest = encode(&mut t, &mut input, &mut pages)?.context("missing page digest")?;
    io::copy(&mut input, &mut io::sink())?;
    pages.sync_all()?;
    spud_format::verify_ple(&mut pages, std::slice::from_ref(&t), &digest)?;
    let proof = spud_gguf::PleDigests {
        source: hex::encode(input.digest.finalize()),
        tensor: t.sha256,
        pages: digest,
    };
    let (mut meta, mut out) = Temporary::create(&receipt)?;
    serde_json::to_writer(&mut out, &proof)?;
    out.sync_all()?;
    drop((out, pages));
    staged.1 = false;
    meta.1 = false;
    publish(&meta, &staged, &receipt, output)?;
    println!(
        "Verified {} Q8_0 page bytes, SHA-256 {}",
        t.stored_bytes, proof.pages
    );
    Ok(())
}

#[cfg(test)]
mod tests;
