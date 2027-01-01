use crate::{
    Manifest, RequiredFile, Tensor,
    graph::Role,
    layout::{Layout, PAGE},
    read_manifest,
};
use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};

/// Hash the original byte order, and for PLE also hash complete physical pages.
fn transform(
    t: &Tensor,
    input: &mut impl Read,
    output: &mut impl Write,
    inverse: bool,
) -> Result<(String, Option<String>)> {
    let mut left = t.encoding.bytes(&t.dims)?;
    let mut clear = Sha256::new();
    let mut physical = Sha256::new();
    let unit = match t.layout {
        Layout::Ple4096 => {
            let row = (left / t.dims[1]) as usize;
            (PAGE / row) * row
        }
        Layout::DenseLe | Layout::BlockLe => PAGE,
    };
    let mut plain = vec![0; unit * 512];
    let mut packed = if t.layout == Layout::Ple4096 {
        vec![0; PAGE * 512]
    } else {
        Vec::new()
    };
    while left > 0 {
        let n = left.min(plain.len() as u64) as usize;
        let plain = &mut plain[..n];
        match t.layout {
            Layout::DenseLe | Layout::BlockLe => {
                input.read_exact(plain)?;
                if !inverse {
                    output.write_all(plain)?;
                }
            }
            Layout::Ple4096 => {
                let pages = &mut packed[..n.div_ceil(unit) * PAGE];
                if inverse {
                    input.read_exact(pages)?;
                    for (rows, page) in plain.chunks_mut(unit).zip(pages.as_chunks::<PAGE>().0) {
                        rows.copy_from_slice(&page[..rows.len()]);
                        ensure!(
                            page[rows.len()..].iter().all(|&b| b == 0),
                            "nonzero PLE padding"
                        );
                    }
                } else {
                    input.read_exact(plain)?;
                    for (rows, page) in plain.chunks(unit).zip(pages.as_chunks_mut::<PAGE>().0) {
                        page[..rows.len()].copy_from_slice(rows);
                        page[rows.len()..].fill(0);
                    }
                    output.write_all(pages)?;
                }
                physical.update(&*pages);
            }
        }
        if inverse {
            output.write_all(plain)?;
        }
        clear.update(&*plain);
        left -= n as u64;
    }
    let pages = (t.layout == Layout::Ple4096).then(|| hex::encode(physical.finalize()));
    Ok((hex::encode(clear.finalize()), pages))
}

pub fn encode(
    t: &mut Tensor,
    input: &mut impl Read,
    output: &mut impl Write,
) -> Result<Option<String>> {
    ensure!(
        t.layout == Layout::for_tensor(t.encoding, t.role == Role::Ple)
            && t.layout.stored_bytes(t.encoding, &t.dims)? == t.stored_bytes,
        "invalid encoding request"
    );
    let (digest, pages) = transform(t, input, output, false)?;
    t.sha256 = digest;
    Ok(pages)
}

fn padding(input: &mut (impl Read + Seek), next: u64) -> Result<()> {
    let mut buf = [0u8; PAGE];
    let count = next
        .checked_sub(input.stream_position()?)
        .context("overlapping data")?;
    ensure!(count <= PAGE as u64, "invalid page padding");
    input.read_exact(&mut buf[..count as usize])?;
    ensure!(buf.iter().all(|&b| b == 0), "nonzero pack padding");
    Ok(())
}

fn open_required<R: Seek>(
    path: &Path,
    required: &[RequiredFile<'_>],
    mut open: impl FnMut(&Path) -> io::Result<R>,
) -> Result<BTreeMap<Role, R>> {
    let mut files = BTreeMap::new();
    for spec in required {
        let role = spec.tensor.role;
        ensure!(
            !files.contains_key(&role),
            "duplicate resource for {role:?}"
        );
        let mut file = open(&path.with_extension(spec.extension))
            .with_context(|| format!("opening .{}", spec.extension))?;
        spec.check_length(file.seek(SeekFrom::End(0))?)?;
        file.rewind()?;
        files.insert(role, file);
    }
    Ok(files)
}

/// Resolve only the resources of a validated manifest. Keep the exact handles
/// used for the length and optional payload checks, without reopening by path.
pub fn read_with_resources<R: Read + Seek + Send>(
    pack: &mut (impl Read + Seek),
    path: &Path,
    check_payloads: bool,
    open: impl FnMut(&Path) -> io::Result<R>,
) -> Result<(Manifest, BTreeMap<Role, R>)> {
    let (manifest, files, _) = read_with_digest(pack, path, check_payloads, open)?;
    Ok((manifest, files))
}

/// Carry the digest of the exact directory bytes validated by this read.
pub fn read_with_digest<R: Read + Seek + Send>(
    pack: &mut (impl Read + Seek),
    path: &Path,
    check_payloads: bool,
    open: impl FnMut(&Path) -> io::Result<R>,
) -> Result<(Manifest, BTreeMap<Role, R>, [u8; 32])> {
    let (manifest, digest) = crate::read_manifest_digest(pack)?;
    let mut files = open_required(path, &manifest.required_files()?, open)?;
    if check_payloads {
        if let Some(ple) = files.get_mut(&Role::Ple) {
            manifest.verify_contents(pack, ple)?;
        } else {
            manifest.verify_main(pack)?;
        }
    }
    Ok((manifest, files, digest))
}

pub fn verify(
    pack: &mut (impl Read + Seek),
    ple: &mut (impl Read + Seek + Send),
) -> Result<Manifest> {
    let manifest = read_manifest(pack)?;
    manifest.verify_contents(pack, ple)?;
    Ok(manifest)
}

impl Manifest {
    pub fn verify_main(&self, pack: &mut (impl Read + Seek)) -> Result<()> {
        ensure!(
            self.required_files()?.is_empty(),
            "missing required companion"
        );
        checks::main_file(
            pack,
            &self.tensors,
            &std::sync::atomic::AtomicBool::new(false),
        )
    }

    /// Verify against the manifest used for planning, on the original handles.
    pub fn verify_contents(
        &self,
        pack: &mut (impl Read + Seek),
        ple: &mut (impl Read + Seek + Send),
    ) -> Result<()> {
        if self.ple.is_none() {
            return self.verify_main(pack);
        }
        verify_payloads(pack, ple, &self.tensors, &self.ple_sha256)
    }
}

/// Validate an already opened page source with the same padding, logical
/// tensor and full-page digest checks as v2.
pub fn verify_ple(ple: &mut (impl Read + Seek), tensors: &[Tensor], expected: &str) -> Result<()> {
    checks::sidecar(
        ple,
        RequiredFile::ple(tensors)?,
        expected,
        &std::sync::atomic::AtomicBool::new(false),
    )
}

pub fn verify_v2(
    inventory: &crate::Inventory,
    pack: &mut (impl Read + Seek),
    side: Option<&mut (impl Read + Seek + Send)>,
) -> Result<()> {
    if inventory.ple.is_some() {
        verify_payloads(
            pack,
            side.context("missing required companion")?,
            &inventory.tensors,
            &inventory.ple_sha256,
        )
    } else {
        checks::main_file(
            pack,
            &inventory.tensors,
            &std::sync::atomic::AtomicBool::new(false),
        )
    }
}

mod checks;
pub use checks::sha256_stream;

fn verify_payloads(
    pack: &mut (impl Read + Seek),
    ple: &mut (impl Read + Seek + Send),
    tensors: &[Tensor],
    ple_sha256: &str,
) -> Result<()> {
    // Each handle has one reader. Only complete, ordered chunks move
    // to the digest workers. Never publish a partially verified model.
    let required = RequiredFile::ple(tensors)?;
    use std::sync::atomic::{AtomicBool, Ordering};
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let side = std::thread::Builder::new().spawn_scoped(scope, || {
            let result = checks::sidecar(ple, required, ple_sha256, &stop);
            if result.is_err() {
                stop.store(true, Ordering::Relaxed);
            }
            result
        })?;
        let main = checks::main_file(pack, tensors, &stop);
        if main.is_err() {
            stop.store(true, Ordering::Relaxed);
        }
        let pages = side
            .join()
            .map_err(|_| anyhow::anyhow!("PLE verification thread panicked"))?;
        // Preserve the actual digest or I/O failure, including sidecar-first failures.
        if main.as_ref().is_err_and(|e| e.is::<checks::Cancelled>()) {
            pages?;
        } else {
            main?;
            pages?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests;
