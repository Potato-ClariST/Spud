//! Independent scalar, single-stream decoder and checked weight sources.
mod attention;
mod direct;
mod nemochonk;
mod pages;
mod shards;
mod source;
pub use shards::Shards;
pub use source::{Backing, Main};
pub use source::{WeightReader, WeightSource};
use std::sync::Arc;
mod decoder;
pub mod dense;
mod grids;
pub mod quant;
use anyhow::{Context, Result, ensure};
pub use attention::roundtrip_q8;
pub use decoder::{Mtp, State, addresses};
use spud_format::{
    Inventory, Tensor,
    graph::Role,
    layout::{Encoding, Layout, PAGE},
    read_with_digest,
};
pub use spud_gguf::{gguf, inputs::open_read};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub type Pack = Weights<File>;
pub type GgufSource = Weights<Arc<Shards>>;
pub type Model = Weights<Main>;

pub struct Weights<S> {
    pub inventory: Inventory,
    pub directory_digest: [u8; 32],
    main: S,
    side: Option<File>,
    pub spec: spud_format::ModelSpec,
    indices: HashMap<String, usize>,
}

impl Pack {
    pub fn open(path: &Path, check_payloads: bool) -> Result<Self> {
        Self::from_file(
            spud_gguf::inputs::open_read(path).context("opening .spud")?,
            path,
            check_payloads,
        )
    }
    fn from_file(mut main: File, path: &Path, check_payloads: bool) -> Result<Self> {
        let (manifest, mut resources, digest) = read_with_digest(
            &mut main,
            path,
            check_payloads,
            spud_gguf::inputs::open_read,
        )?;
        let spec = manifest.model_spec()?;
        Ok(Self::new(
            manifest.into(),
            digest,
            main,
            resources.remove(&Role::Ple),
            spec,
        ))
    }
    pub fn verify_contents(&mut self) -> Result<()> {
        spud_format::verify_v2(&self.inventory, &mut self.main, self.side.as_mut())
    }
}

impl Model {
    pub fn open(path: &Path, check_payloads: bool) -> Result<Self> {
        Self::open_with_ple(path, None, check_payloads)
    }

    /// Probe and parse on the same handle. The v2 trust switch cannot
    /// suppress GGUF identity or page verification.
    pub fn open_with_ple(path: &Path, ple: Option<&Path>, check_payloads: bool) -> Result<Self> {
        Self::detect(path, ple, check_payloads, false)
    }

    /// Directory-only lookups may tokenize or simulate memory. They have
    /// no usable GGUF reader, storage handles, profile or history identity.
    pub fn describe(path: &Path, ple: Option<&Path>) -> Result<Self> {
        Self::detect(path, ple, false, true)
    }

    fn detect(
        path: &Path,
        ple: Option<&Path>,
        check_payloads: bool,
        describe: bool,
    ) -> Result<Self> {
        let mut file = spud_gguf::inputs::open_read(path)
            .with_context(|| format!("opening {}", path.display()))?;
        let mut magic = [0; 4];
        file.read_exact(&mut magic)?;
        file.rewind()?;
        if magic == *b"GGUF" {
            Ok(GgufSource::from_file(file, path, ple, describe)?.map(Main::Gguf))
        } else {
            ensure!(ple.is_none(), "--ple is for direct GGUF only");
            Ok(Pack::from_file(file, path, check_payloads)?.map(Main::V2))
        }
    }
    /// Keep the portable content digest stable for profiles. A registration
    /// additionally pins every Windows GGUF file object, even if a replacement
    /// has byte-for-byte identical data.
    pub fn registration(&self) -> Result<[u8; 32]> {
        #[cfg(windows)]
        if let Main::Gguf(shards) = &self.main {
            use sha2::{Digest, Sha256};
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Storage::FileSystem::{
                BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
            };
            ensure!(
                !self.inventory.sources.is_empty(),
                "cannot register an unverified directory"
            );
            let mut sha = Sha256::new();
            sha.update(self.directory_digest);
            for f in shards.files().iter().chain(self.side.iter()) {
                let mut info = BY_HANDLE_FILE_INFORMATION::default();
                // SAFETY: f owns the handle and the output record is writable.
                if unsafe { GetFileInformationByHandle(f.as_raw_handle(), &mut info) } == 0 {
                    return Err(std::io::Error::last_os_error().into());
                }
                for id in [
                    info.dwVolumeSerialNumber,
                    info.nFileIndexHigh,
                    info.nFileIndexLow,
                ] {
                    sha.update(id.to_le_bytes());
                }
            }
            return Ok(sha.finalize().into());
        }
        Ok(self.directory_digest)
    }
    pub fn is_gguf(&self) -> bool {
        matches!(self.main, Main::Gguf(_))
    }
    pub fn verify_contents(&mut self) -> Result<()> {
        match &mut self.main {
            Main::V2(file) => spud_format::verify_v2(&self.inventory, file, self.side.as_mut()),
            Main::Gguf(_) => {
                ensure!(!self.inventory.sources.is_empty(), "directory only");
                Ok(())
            } // Always verified before the model is returned.
        }
    }
    pub fn verify_for_serving(&mut self) -> Result<()> {
        match (&mut self.main, &mut self.side) {
            (Main::V2(main), Some(side)) => pages::verify(side, |reader| {
                spud_format::verify_v2(&self.inventory, main, Some(reader))
            }),
            _ => self.verify_contents(),
        }
    }
}

impl<S: Backing> Weights<S> {
    fn new(
        inventory: Inventory,
        directory_digest: [u8; 32],
        main: S,
        side: Option<File>,
        spec: spud_format::ModelSpec,
    ) -> Self {
        let indices = inventory
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Self {
            inventory,
            directory_digest,
            main,
            side,
            spec,
            indices,
        }
    }
    fn map<T>(self, f: impl FnOnce(S) -> T) -> Weights<T> {
        Weights {
            inventory: self.inventory,
            directory_digest: self.directory_digest,
            main: f(self.main),
            side: self.side,
            spec: self.spec,
            indices: self.indices,
        }
    }
    pub fn ple_hash(&self) -> Result<&spud_format::graph::PleHash> {
        WeightSource::ple_hash(self)
    }
    pub fn ple_encoding(&self) -> Option<Encoding> {
        WeightSource::ple_encoding(self)
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        let i = self
            .indices
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        Ok(&self.inventory.tensors[*i])
    }

    /// Read a single logical row, including rows sharing PLE pages.
    pub fn row(&mut self, name: &str, row: u64) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        let columns = t.dims[0] as usize;
        let rows = t.dims.iter().skip(1).product::<u64>();
        ensure!(row < rows, "{name} row {row} out of bounds");
        let (enc, layout) = (t.encoding, t.layout);
        let size = enc.bytes(&t.dims[..1])? as usize;
        let pos = row * size as u64;
        let mut out = vec![0.; columns];
        let data = match layout {
            Layout::Ple4096 => {
                let per = (PAGE / size) as u64;
                let mut page = [0; PAGE];
                let side = self.side.as_mut().context("missing PLE sidecar")?;
                side.seek(SeekFrom::Start(row / per * PAGE as u64))?;
                side.read_exact(&mut page)?;
                let start = (row % per) as usize * size;
                page[start..start + size].to_vec()
            }
            Layout::DenseLe | Layout::BlockLe => {
                let off = t.offset + pos;
                let mut data = vec![0; size];
                self.read_range(off, &mut data)?;
                data
            }
        };
        decode(enc, &data, &mut out)?;
        ensure!(
            out.iter().all(|x| x.is_finite()),
            "nonfinite {name} row {row}"
        );
        Ok(out)
    }

    fn vector(&mut self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        ensure!(
            t.role != Role::Ple && t.stored_bytes <= 1 << 20,
            "oversized small tensor {name}"
        );
        let mut bytes = vec![0; t.stored_bytes as usize];
        let mut out = vec![0.; t.dims.iter().product::<u64>() as usize];
        let (offset, enc) = (t.offset, t.encoding);
        self.read_range(offset, &mut bytes)?;
        decode(enc, &bytes, &mut out)?;
        ensure!(out.iter().all(|x| x.is_finite()), "nonfinite {name}");
        Ok(out)
    }

    fn project(
        &mut self,
        backend: &mut dyn Gemv,
        name: &str,
        expert: Option<usize>,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        ensure!(
            t.role != Role::Ple
                && t.dims.len() == 2 + usize::from(expert.is_some())
                && t.dims[0] == x.len() as u64,
            "bad matrix shape for {name}"
        );
        let (enc, rows) = (t.encoding, t.dims[1] as usize);
        let row_bytes = enc.bytes(&t.dims[..1])? as usize;
        let stride = rows * row_bytes;
        let index = expert.unwrap_or(0);
        ensure!(
            index < t.dims.get(2).copied().unwrap_or(1) as usize,
            "invalid expert index"
        );
        let start = t.offset + (stride * index) as u64;
        let mut input = self.reader()?;
        input.seek(SeekFrom::Start(start))?;
        // Bound reads even for the vocabulary projection.
        let chunk = ((8 << 20) / row_bytes).clamp(1, rows);
        let mut data = vec![0; row_bytes * chunk];
        let mut out = vec![0.; rows];
        for y in out.chunks_mut(chunk) {
            let packed = &mut data[..row_bytes * y.len()];
            input.read_exact(packed)?;
            backend
                .gemv(enc, packed, x, y)
                .with_context(|| format!("projecting {name}"))?;
        }
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "nonfinite result from {name}"
        );
        Ok(out)
    }
}

fn decode(enc: Encoding, plain: &[u8], out: &mut [f32]) -> Result<()> {
    let (n, size) = enc.block();
    ensure!(
        out.len().is_multiple_of(n) && plain.len() == out.len() / n * size,
        "invalid {enc:?} row"
    );
    for (b, dst) in plain.chunks_exact(size).zip(out.chunks_exact_mut(n)) {
        quant::block(enc, b, dst)?;
    }
    Ok(())
}

pub trait Gemv {
    /// Native little-endian block matrix with contiguous input dimension.
    fn gemv(&mut self, enc: Encoding, packed: &[u8], x: &[f32], y: &mut [f32]) -> Result<()>;
}

pub struct Scalar;
impl Gemv for Scalar {
    fn gemv(&mut self, enc: Encoding, packed: &[u8], x: &[f32], y: &mut [f32]) -> Result<()> {
        let bytes = enc.bytes(&[x.len() as u64])? as usize;
        ensure!(
            bytes.checked_mul(y.len()) == Some(packed.len()),
            "bad matrix size"
        );
        let mut values = vec![0.; x.len()];
        for (row, result) in packed.chunks_exact(bytes).zip(y) {
            decode(enc, row, &mut values)?;
            *result = dot(&values, x);
        }
        Ok(())
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn rms(x: &mut [f32], gain: &[f32]) {
    assert_eq!(x.len(), gain.len());
    let inv = (dot(x, x) / x.len() as f32 + 1e-6).sqrt().recip();
    for (v, w) in x.iter_mut().zip(gain) {
        *v *= inv * w;
    }
}

/// Opt-in numerical diagnostics. Values live only for the duration of a call.
/// Two residual reads occur per layer, attention first and then feed-forward.
pub trait Observer {
    fn values(&mut self, layer: usize, op: &str, values: &[f32]) -> Result<()>;
    fn indices(&mut self, layer: usize, op: &str, ids: &[u32]) -> Result<()>;
}

struct Layer<'a, S: Backing> {
    pack: &'a mut Weights<S>,
    backend: &'a mut dyn Gemv,
    prefix: String,
    index: usize,
    observer: Option<&'a mut dyn Observer>,
}

impl<S: Backing> Layer<'_, S> {
    fn trace(&mut self, op: &str, values: &[f32]) -> Result<()> {
        if let Some(obs) = &mut self.observer {
            obs.values(self.index, op, values)?;
        }
        Ok(())
    }
    fn get(&mut self, name: &str) -> Result<Vec<f32>> {
        self.pack.vector(&format!("{}{name}", self.prefix))
    }
    fn mv(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        self.pack.project(
            self.backend,
            &format!("{}{name}.weight", self.prefix),
            None,
            x,
        )
    }
}
