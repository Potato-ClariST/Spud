use super::*;
pub struct Pinned(pub(super) Handle, pub(super) usize);

#[derive(Debug)]
pub(in crate::resident) struct PinExhausted(usize);

impl std::fmt::Display for PinExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "out of memory allocating pinned host buffer ({} bytes)",
            self.0
        )
    }
}
impl std::error::Error for PinExhausted {}

#[cfg(test)]
thread_local! {
    pub(in crate::resident) static FAIL_NEXT_WEIGHT_MAP: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    pub(in crate::resident) static NEXT_PIN_ERROR: std::cell::Cell<Option<i32>> = const { std::cell::Cell::new(None) };
}

mod rows;
pub(in crate::resident) use rows::HostRows;

/// Host weights have a single owner. The GPU writes the mapped alias only
/// during exclusive, fenced promotion or undo. Runtime drains before free.
pub enum HostWeights {
    Pageable(Vec<u8>),
    Mapped(Pinned, Span, usize),
}

// SAFETY: a shared borrow exposes only initialized, read-only bytes. Rayon
// readers join before a swap. Only the owning thread submits HIP work.
unsafe impl Sync for HostWeights {}

// Raw mapped storage is owned here until every requested byte was read.
// Pass an exclusive borrow to the file thread, never the HIP owner itself.
pub(in crate::resident) struct WeightBuffer {
    pub(super) storage: HostWeights,
    pub(super) complete: bool,
}

pub(in crate::resident) struct WeightRead<'a>(
    &'a mut WeightBuffer,
    #[cfg(feature = "matrix-trial")] Option<Vec<std::ops::Range<usize>>>,
);
// SAFETY: the scoped reader only writes through an exclusive borrow and
// never calls HIP or frees the allocation. Owner joins before publishing.
unsafe impl Send for WeightRead<'_> {}

impl WeightRead<'_> {
    pub fn read(self, reader: &mut dyn spud_reference::WeightReader, offset: u64) -> Result<()> {
        #[cfg(feature = "matrix-trial")]
        if let Some(spans) = self.1 {
            self.0.complete = false;
            let mut written = 0;
            for span in spans {
                let start = offset
                    .checked_add(span.start as u64)
                    .context("expert offset")?;
                self.0.read_part(reader, start, written, span.len())?;
                written += span.len();
            }
            ensure!(written == self.0.len(), "incomplete expert partition");
            self.0.complete = true;
            return Ok(());
        }
        self.0.read(reader, offset)
    }

    #[cfg(feature = "matrix-trial")]
    pub fn partition(mut self, spans: Vec<std::ops::Range<usize>>) -> Self {
        self.1 = Some(spans);
        self
    }
}

#[cfg(feature = "matrix-trial")]
mod staged;
#[cfg(feature = "matrix-trial")]
pub(in crate::resident) use staged::StagedWrite;

impl WeightBuffer {
    pub fn new(n: usize, map: bool) -> Result<Self> {
        let storage = if map && n > 0 {
            ensure!(n.is_multiple_of(4));
            #[cfg(test)]
            if FAIL_NEXT_WEIGHT_MAP.take() {
                return Err(PinExhausted(n).into());
            }
            // No slice is formed until read() reports a complete transfer.
            let (host, device) = unsafe { Exchange::map_uninit(n / 4) }?;
            HostWeights::Mapped(host, device, 0)
        } else {
            HostWeights::new(n, false)?
        };
        Ok(Self {
            storage,
            complete: n == 0,
        })
    }
    pub fn writer(&mut self) -> WeightRead<'_> {
        WeightRead(
            self,
            #[cfg(feature = "matrix-trial")]
            None,
        )
    }
    pub fn read(
        &mut self,
        reader: &mut dyn spud_reference::WeightReader,
        offset: u64,
    ) -> Result<()> {
        self.complete = false;
        self.read_part(reader, offset, 0, self.len())?;
        self.complete = true;
        Ok(())
    }
    fn len(&self) -> usize {
        match &self.storage {
            HostWeights::Mapped(host, _, _) => host.1 * 4,
            HostWeights::Pageable(bytes) => bytes.len(),
        }
    }
    fn read_part(
        &mut self,
        reader: &mut dyn spud_reference::WeightReader,
        offset: u64,
        at: usize,
        len: usize,
    ) -> Result<()> {
        use std::{io::SeekFrom, os::windows::io::AsRawHandle};
        use windows_sys::Win32::Storage::FileSystem::ReadFile;
        ensure!(
            at <= self.len() && len <= self.len() - at,
            "expert read outside allocation"
        );
        reader.seek(SeekFrom::Start(offset))?;
        let dst = match &mut self.storage {
            HostWeights::Mapped(host, _, _) => host.0.cast::<u8>(),
            HostWeights::Pageable(bytes) => bytes.as_mut_ptr(),
        }
        .wrapping_add(at);
        let Some((file, physical)) = reader.direct_range(offset, len as u64)? else {
            // Generic readers receive initialized scratch only. Never expose
            // uninitialized pinned bytes through a safe Read implementation.
            let mut bytes = vec![0u8; len.min(1 << 20)];
            for offset in (0..len).step_by(1 << 20) {
                let n = bytes.len().min(len - offset);
                reader.read_exact(&mut bytes[..n])?;
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(offset), n) };
            }
            return Ok(());
        };
        let mut pos = 0;
        while pos < len {
            let chunk = (len - pos).min(8 << 20) as u32;
            let mut count = 0;
            // Synchronous handles accept an explicit offset. Duplicated handles
            // share a cursor, so a prior seek is insufficient for concurrent reads.
            let mut at: windows_sys::Win32::System::IO::OVERLAPPED = unsafe { std::mem::zeroed() };
            let start = physical + pos as u64;
            at.Anonymous.Anonymous.Offset = start as u32;
            at.Anonymous.Anonymous.OffsetHigh = (start >> 32) as u32;
            // SAFETY: synchronous file handle, stable exclusive destination,
            // bounded by len. ReadFile writes and never reads the raw bytes.
            if unsafe {
                ReadFile(
                    file.as_raw_handle(),
                    dst.add(pos),
                    chunk,
                    &mut count,
                    &mut at,
                )
            } == 0
            {
                return Err(std::io::Error::last_os_error().into());
            }
            ensure!(count != 0 && count <= chunk, "truncated host weight");
            pos += count as usize;
        }
        Ok(())
    }
    pub fn finish(self) -> Result<HostWeights> {
        ensure!(self.complete, "incomplete host weight");
        Ok(self.storage)
    }
}

impl HostWeights {
    /// Keep this owner alive for every use of the returned embedding view.
    pub(in crate::resident) fn embedding(
        source: &dyn spud_reference::WeightSource,
        t: &spud_format::Tensor,
        live: &crate::hip::Readings,
        headroom: u64,
        chunk: usize,
    ) -> Result<(Self, crate::ops::Matrix)> {
        use crate::plan::tiers::{Budget, LayerTier};
        let bytes = t.stored_bytes;
        ensure!(
            chunk > 0 && t.dims.len() == 2 && bytes > 0,
            "invalid embedding storage"
        );
        ensure!(
            Budget::live(live, headroom).room(LayerTier::Mapped) >= bytes,
            "insufficient budget for pinned token embeddings"
        );
        let mut owner = Self::new(usize::try_from(bytes)?, true)?;
        for (i, part) in owner.chunks_mut(chunk).enumerate() {
            source.read_range(t.offset + (i * chunk) as u64, part)?;
        }
        let m = crate::ops::Matrix {
            data: owner.device().context("missing mapped embedding")?,
            enc: t.encoding,
            k: t.dims[0] as usize,
            n: t.dims[1] as usize,
        };
        Ok((owner, m))
    }

    pub fn new(n: usize, map: bool) -> Result<Self> {
        if map && n != 0 {
            ensure!(n.is_multiple_of(4));
            let (host, device) = Exchange::map(n / 4).with_context(|| {
                format!("mapping {n} host expert bytes (omit --device-routing for CPU overflow)")
            })?;
            Ok(Self::Mapped(host, device, 0))
        } else {
            let mut data = Vec::new();
            data.try_reserve_exact(n)
                .context("host expert allocation")?;
            data.resize(n, 0);
            Ok(Self::Pageable(data))
        }
    }

    // A tuning worker keeps an overlapping prefix in both memories.
    // Only change the visible suffix between fully drained requests.
    pub fn suffix(&mut self, bytes: usize) -> Result<()> {
        match self {
            Self::Mapped(_, device, offset) if bytes <= device.size() => {
                *offset = device.size() - bytes
            }
            Self::Pageable(data) if bytes == data.len() => (),
            _ => anyhow::bail!("expert suffix outside mapped allocation"),
        }
        Ok(())
    }
    pub fn device(&self) -> Option<Span> {
        match self {
            Self::Mapped(_, device, offset) => Some(device.part(*offset, device.size() - offset)),
            Self::Pageable(_) => None,
        }
    }
    /// Page-locked bytes can be the direct source of an asynchronous copy.
    pub fn pinned(&self) -> bool {
        matches!(self, Self::Mapped(..))
    }
}

impl std::ops::Deref for HostWeights {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Pageable(v) => v,
            Self::Mapped(p, _, offset) => {
                &(unsafe { std::slice::from_raw_parts(p.0.cast(), p.1 * 4) })[*offset..]
            }
        }
    }
}

impl std::ops::DerefMut for HostWeights {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Pageable(v) => v,
            Self::Mapped(p, _, offset) => &mut p.bytes()[*offset..],
        }
    }
}

#[cfg(test)]
impl From<Vec<u8>> for HostWeights {
    fn from(v: Vec<u8>) -> Self {
        Self::Pageable(v)
    }
}

impl Pinned {
    pub(in crate::resident) fn allocated_bytes(&self) -> Result<u64> {
        (self.1 as u64)
            .checked_mul(size_of::<f32>() as u64)
            .context("pinned allocation size overflow")
    }

    pub fn new(n: usize) -> Result<Self> {
        Self::try_new(n)?.context(PinExhausted(Self::byte_len(n)?))
    }

    fn byte_len(n: usize) -> Result<usize> {
        n.checked_mul(4)
            .filter(|&len| len <= isize::MAX as usize)
            .context("invalid host allocation length")
    }

    pub(super) fn try_new(n: usize) -> Result<Option<Self>> {
        if n == 0 {
            return Ok(Some(Self(
                std::ptr::NonNull::<f32>::dangling().as_ptr().cast(),
                0,
            )));
        }
        let bytes = Self::byte_len(n)?;
        fn allocate(out: &mut Handle, bytes: usize) -> i32 {
            #[cfg(test)]
            if let Some(code) = NEXT_PIN_ERROR.take() {
                assert_ne!(code, 0);
                return code;
            }
            unsafe { hipHostMalloc(out, bytes, 0) }
        }
        let mut ptr = null_mut();
        match allocate(&mut ptr, bytes) {
            HIP_ERROR_OUT_OF_MEMORY => return Ok(None),
            code => check(code)?,
        }
        // Initialize before forming Rust references.
        ensure!(!ptr.is_null(), "null pinned host address");
        unsafe { ptr.write_bytes(0, bytes) };
        Ok(Some(Self(ptr, n)))
    }
    pub fn data(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.cast(), self.1) }
    }
    pub fn bytes(&mut self) -> &mut [u8] {
        // All bit patterns remain valid when this storage returns to FP32.
        unsafe { std::slice::from_raw_parts_mut(self.0.cast(), self.1 * 4) }
    }
}
impl Drop for Pinned {
    fn drop(&mut self) {
        if self.1 == 0 {
            return;
        }
        unsafe {
            hipHostFree(self.0);
        }
    }
}

/// Radiance r4d_ar_oneshot_2rank_exact.hip (a0958bd6), Apache-2.0.
/// Copyright 2026 Deadcode and the radiance contributors. Adapt the
/// coherent host mailbox to one device with separate addresses.
/// Keep batch staging separate so PLE never borrows in-flight CPU results.
pub struct Exchange {
    pub batch: HostRows,
    pub(super) mapped: Option<(Pinned, Span)>,
}

impl Exchange {
    pub fn new(tile: usize, rdna4: bool) -> Result<Self> {
        let n = crate::plan::EXCHANGE_FLOATS as usize;
        let batch = HostRows::new(tile.checked_mul(n).context("exchange overflow")?)?;
        if matches!(batch, HostRows::Pageable(_)) {
            eprintln!(
                "Pinned exchange unavailable. Using pageable RAM for synchronous batch copies."
            );
        }
        let mapped = if rdna4 {
            match Self::map(n) {
                Ok(pair) => Some(pair),
                Err(e) => {
                    eprintln!("Coherent decode exchange unavailable ({e}), using blocking copies");
                    None
                }
            }
        } else {
            None
        };
        Ok(Self { batch, mapped })
    }

    pub(in crate::resident) fn map(n: usize) -> Result<(Pinned, Span)> {
        let (host, device) = unsafe { Self::map_uninit(n) }?;
        if n != 0 {
            unsafe { host.0.write_bytes(0, Pinned::byte_len(n)?) };
        }
        Ok((host, device))
    }

    // Caller must initialize the full allocation before any slice or GPU view.
    unsafe fn map_uninit(n: usize) -> Result<(Pinned, Span)> {
        if n == 0 {
            return Ok((Pinned::new(0)?, Span(null_mut(), 0)));
        }
        let bytes = Pinned::byte_len(n)?;
        const COHERENT_MAPPED: u32 = 0x40000000 | 2;
        let mut ptr = null_mut();
        let mut device = null_mut();
        unsafe {
            let code = hipHostMalloc(&mut ptr, bytes, COHERENT_MAPPED);
            if code == HIP_ERROR_OUT_OF_MEMORY {
                return Err(PinExhausted(bytes).into());
            }
            check(code)?;
            ensure!(!ptr.is_null(), "null mapped host address");
            let host = Pinned(ptr, n);
            check(hipHostGetDevicePointer(&mut device, ptr, 0))?;
            ensure!(!device.is_null(), "null mapped device address");
            Ok((host, Span(device, bytes)))
        }
    }

    pub fn address(&self) -> Option<Span> {
        self.mapped.as_ref().map(|m| m.1)
    }

    pub(in crate::resident) fn mapped_bytes(&self) -> Result<u64> {
        self.mapped
            .as_ref()
            .map_or(Ok(0), |(owner, _)| owner.allocated_bytes())
    }

    #[cfg(test)]
    pub fn scores(&mut self, n: usize) -> &[f32] {
        if let Some((host, _)) = self.mapped.as_ref().filter(|_| n == 1) {
            // Only the suffix starting at float 2304 is read by the mix.
            return unsafe { std::slice::from_raw_parts(host.0.cast::<f32>().add(2048), 256) };
        }
        &self.batch.data()[n * 2048..n * 2304]
    }

    /// The default stream publishes inputs only after consuming the previous
    /// mix. Wait before creating a mutable host view, including on retries.
    pub fn receive(&mut self, g: &Gpu, input: Span, router: Option<Span>) -> Result<&mut [f32]> {
        let (host, device) = self.mapped.as_mut().context("missing decode exchange")?;
        ensure!(input.size() >= 2304 * 4, "invalid decode exchange input");
        if let Some(weights) = router {
            ensure!(weights.size() == 256 * 2048 * 4);
            g.launch(
                c"router_f32_mapped",
                64,
                128,
                &mut [input.into(), weights.into(), (*device).into()],
            )?;
        } else {
            g.launch(
                c"publish_router",
                9,
                256,
                &mut [input.into(), (*device).into()],
            )?;
        }
        let start = g.timer();
        check(unsafe { hipStreamSynchronize(null_mut()) })?;
        g.record("router.mapped_wait", start, 2304 * 4);
        Ok(host.data())
    }
}

#[test]
fn empty_and_overflowing_pinned_buffers_need_no_device() {
    let mut p = Pinned::new(0).unwrap();
    assert!(p.data().is_empty() && p.bytes().is_empty());
    let (mut p, d) = Exchange::map(0).unwrap();
    assert!(p.data().is_empty() && d.size() == 0);
    assert!(Pinned::new(usize::MAX).is_err());
}
