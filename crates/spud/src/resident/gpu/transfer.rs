use super::*;
// The loader owns the compute stream until all slabs have been filled.
// Read into one slot while HIP copies the other. A pageable fallback never
// enters asynchronous DMA, and both slots together use the old 8 MiB budget.
pub(in crate::resident) struct WeightUploads {
    pub(super) slots: [HostRows; 2],
    pub(super) next: usize,
    pub(super) pending: bool,
    pub(super) filled: usize,
    pub copies: usize,
    pending_end: Option<u64>,
}

impl WeightUploads {
    pub fn new() -> Result<Self> {
        Ok(Self {
            slots: [HostRows::new(1 << 20)?, HostRows::new(1 << 20)?],
            next: 0,
            pending: false,
            filled: 0,
            copies: 0,
            pending_end: None,
        })
    }
    pub(super) fn wait(&mut self) -> Result<()> {
        if self.pending {
            // Disk reads can completely cover a copy. Avoid a full-device
            // fence, including when a copy has already finished.
            match unsafe { hipStreamQuery(null_mut()) } {
                HIP_ERROR_NOT_READY => check(unsafe { hipStreamSynchronize(null_mut()) })?,
                status => check(status)?,
            }
            self.pending = false;
        }
        Ok(())
    }
    pub fn append(
        &mut self,
        input: &mut impl std::io::Read,
        slab: Span,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        let result = self.append_inner(input, slab, offset, len);
        if result.is_err() {
            self.filled = 0;
            self.pending_end = None;
        }
        result
    }
    fn append_inner(
        &mut self,
        input: &mut impl std::io::Read,
        slab: Span,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        ensure!(self.filled <= offset && offset <= slab.size() && len <= slab.size() - offset);
        if let Some(previous) = self.pending_end {
            ensure!(
                previous == slab.0 as u64 + offset as u64,
                "gap in staged weight slab"
            );
        }
        let end = offset + len;
        let mut pos = offset;
        while pos < end {
            let slot = self.slots[self.next].bytes();
            let n = (end - pos).min(slot.len() - self.filled);
            input.read_exact(&mut slot[self.filled..self.filled + n])?;
            pos += n;
            self.filled += n;
            if self.filled == slot.len() || pos == slab.size() {
                self.wait()?;
                let dst = slab.part(pos - self.filled, self.filled);
                match &self.slots[self.next] {
                    HostRows::Pinned(p) => {
                        // The slot is owned until wait(), including early I/O errors.
                        check(unsafe { hipMemcpyAsync(dst.0, p.0, self.filled, 1, null_mut()) })?;
                        self.pending = true;
                    }
                    HostRows::Pageable(_) => {
                        dst.upload(&self.slots[self.next].bytes()[..self.filled])?
                    }
                }
                self.copies += 1;
                self.next ^= 1;
                self.filled = 0;
            }
        }
        self.pending_end = (self.filled > 0).then_some(slab.0 as u64 + end as u64);
        Ok(())
    }
    pub fn finish(&mut self) -> Result<()> {
        ensure!(self.filled == 0, "incomplete weight slab");
        self.wait()
    }
}

impl Drop for WeightUploads {
    fn drop(&mut self) {
        if self.pending {
            unsafe {
                hipStreamSynchronize(null_mut());
            }
        }
    }
}

/// A single batch of mapped-to-device replica fills, with no host staging.
#[derive(Clone)]
pub(in crate::resident) struct Refresh(std::rc::Rc<RefreshStream>);

pub(super) struct RefreshStream {
    pub(super) stream: Handle,
    pub(super) source: Handle,
    pub(super) done: Handle,
}

impl Refresh {
    pub fn new() -> Result<Self> {
        let mut copy = RefreshStream {
            stream: null_mut(),
            done: null_mut(),
            source: null_mut(),
        };
        unsafe {
            check(hipStreamCreateWithFlags(&mut copy.stream, 1))?;
            check(hipEventCreateWithFlags(&mut copy.source, 2))?;
            check(hipEventCreateWithFlags(&mut copy.done, 2))?;
        }
        Ok(Self(std::rc::Rc::new(copy)))
    }

    pub fn fence(&self) -> Result<()> {
        check(unsafe { hipStreamSynchronize(self.0.stream) })
    }
    pub fn enqueue(&self, g: &Gpu, grid: PageGrid) -> Result<()> {
        unsafe {
            check(hipEventRecord(self.0.source, null_mut()))?;
            check(hipStreamWaitEvent(self.0.stream, self.0.source, 0))?;
        }
        grid.launch_on(g, self.0.stream)?;
        check(unsafe { hipEventRecord(self.0.done, self.0.stream) })
    }

    pub fn wait_on_compute(&self) -> Result<()> {
        check(unsafe { hipStreamWaitEvent(null_mut(), self.0.done, 0) })
    }

    pub fn ready(&self) -> Result<bool> {
        event_complete(self.0.done)
    }
}

pub(super) fn event_complete(event: Handle) -> Result<bool> {
    match unsafe { hipEventQuery(event) } {
        HIP_ERROR_NOT_READY => Ok(false),
        status => check(status).map(|_| true),
    }
}

impl Drop for RefreshStream {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                hipStreamSynchronize(self.stream);
                hipStreamDestroy(self.stream);
            }
            if !self.source.is_null() {
                hipEventDestroy(self.source);
            }
            if !self.done.is_null() {
                hipEventDestroy(self.done);
            }
        }
    }
}

// A slot may be abandoned between uploading its bytes and issuing its
// readers. Never associate a late consumer with the next lap of the ring.
pub(in crate::resident) struct Staged {
    pub span: Span,
    pub(super) generation: u64,
    replicas: Vec<(usize, Span)>,
}

/// Contiguous rows within one physical weight allocation. The caller owns
/// the logical ID mapping, including any shadow before the active suffix.
pub(in crate::resident) fn weight_rows(
    slab: &[u8],
    first: usize,
    count: usize,
    stride: usize,
) -> Result<&[u8]> {
    ensure!(stride > 0 && count > 0, "empty weight copy");
    let start = first
        .checked_mul(stride)
        .context("weight offset overflow")?;
    let bytes = count.checked_mul(stride).context("weight size overflow")?;
    slab.get(start..)
        .and_then(|rows| rows.get(..bytes))
        .context("weight copy crosses allocation boundary")
}

/// Only the GPU module can construct this directly. Model callers must
/// supply an actual pinned owner through CopySource::weights.
#[derive(Clone, Copy)]
pub(in crate::resident) struct PinnedRange<'a>(pub(super) &'a [u8]);

#[derive(Clone, Copy)]
pub(in crate::resident) enum CopySource<'a> {
    Pinned(PinnedRange<'a>),
    Replica(Span),
    /// Prefix of the slot's own prepared host buffer (e.g. a route table).
    Prepared(usize),
}

impl<'a> CopySource<'a> {
    pub fn weights(
        slab: &'a HostWeights,
        first: usize,
        count: usize,
        stride: usize,
    ) -> Result<Self> {
        ensure!(slab.pinned(), "weight copy needs pinned storage");
        Ok(Self::Pinned(PinnedRange(weight_rows(
            slab, first, count, stride,
        )?)))
    }

    fn len(self) -> usize {
        match self {
            Self::Pinned(PinnedRange(data)) => data.len(),
            Self::Replica(span) => span.size(),
            Self::Prepared(bytes) => bytes,
        }
    }
}

/// One ordered device layout for both prefetched triples and staged pairs.
/// Validate the entire request before changing the slot's generation.
#[derive(Default)]
pub(super) struct CopyLayout {
    pub(super) bytes: usize,
    pub(super) local: usize,
    pub(super) replicas: Vec<(usize, Span)>,
}

impl CopyLayout {
    pub(super) fn checked(
        sources: &[CopySource<'_>],
        capacity: usize,
        host: usize,
    ) -> Result<Self> {
        let mut plan = Self::default();
        for &source in sources {
            let len = source.len();
            ensure!(len <= capacity - plan.bytes, "stream slot overflow");
            match source {
                CopySource::Prepared(_) => ensure!(len <= host, "stream slot overflow"),
                CopySource::Replica(span) => {
                    plan.replicas.push((plan.bytes, span));
                    plan.local += len;
                }
                CopySource::Pinned(_) => {}
            }
            plan.bytes += len;
        }
        Ok(plan)
    }
}

#[derive(Default, PartialEq, Eq)]
pub(super) enum TransferState {
    #[default]
    Empty,
    Writing,
    Ready,
    Reading,
    Used,
}

pub struct Transfer {
    pub(super) stream: Handle,
    pub(super) ready: Handle,
    pub(super) used: Handle,
    pub(super) host: Pinned,
    pub(super) device: Span,
    pub(super) state: TransferState,
    pub(super) generation: u64,
    pub(super) submitted_bytes: usize,
    held_bytes: usize,
    /// The stream belongs to an earlier slot, which destroys it.
    pub(super) borrowed: bool,
}

impl Transfer {
    pub(in crate::resident) fn pinned_bytes(&self) -> Result<u64> {
        self.host.allocated_bytes()
    }

    /// Create a slot with its own copy stream, or one that enqueues on the
    /// stream of `share`. A sharing slot must be dropped after its owner
    /// has synchronized, as a slot vector does in index order.
    pub fn new(device: Span, host_bytes: usize, share: Option<&Transfer>) -> Result<Self> {
        // The direct path reads expert weights from separate pinned owners.
        // Its local host buffer only needs space for the routing table.
        ensure!(
            host_bytes != 0
                && host_bytes <= device.size()
                && host_bytes.is_multiple_of(4)
                && device.size().is_multiple_of(4),
            "transfer slot requires a nonempty whole number of words"
        );
        let mut slot = Self {
            stream: share.map_or(null_mut(), |owner| owner.stream),
            ready: null_mut(),
            used: null_mut(),
            host: Pinned::new(host_bytes / 4)?,
            device,
            state: TransferState::Empty,
            generation: 0,
            submitted_bytes: 0,
            held_bytes: 0,
            borrowed: share.is_some(),
        };
        unsafe {
            if !slot.borrowed {
                check(hipStreamCreateWithFlags(&mut slot.stream, 1))?; // nonblocking
            }
            check(hipEventCreateWithFlags(&mut slot.ready, 2))?; // disable timing
            check(hipEventCreateWithFlags(&mut slot.used, 2))?;
        }
        Ok(slot)
    }
    pub fn prepare(&mut self) -> Result<&mut [u8]> {
        // Only the last copy from this pinned buffer must finish. Another
        // slot can already be uploading on the same stream.
        match self.state {
            TransferState::Empty => {}
            TransferState::Writing => check(unsafe { hipStreamSynchronize(self.stream) })?,
            _ => check(unsafe { hipEventSynchronize(self.ready) })?,
        }
        Ok(self.host.bytes())
    }
    pub(super) fn begin_write(&mut self) -> Result<()> {
        match self.state {
            TransferState::Used => check(unsafe { hipStreamWaitEvent(self.stream, self.used, 0) })?,
            // The last read submission did not leave a usable completion event.
            TransferState::Reading => check(unsafe { hipStreamSynchronize(null_mut()) })?,
            _ => {} // Writes on this slot's stream are already ordered.
        }
        self.generation = self
            .generation
            .checked_add(1)
            .context("transfer generation overflow")?;
        self.state = TransferState::Writing;
        Ok(())
    }
    pub(super) fn finish_write(&mut self, bytes: usize) -> Result<Staged> {
        check(unsafe { hipEventRecord(self.ready, self.stream) })?;
        self.submitted_bytes = bytes;
        self.held_bytes = bytes;
        self.state = TransferState::Ready;
        Ok(Staged {
            span: self.device.part(0, bytes),
            generation: self.generation,
            replicas: Vec::new(),
        })
    }
    /// Latest generation per physical slot. Pending copy bytes are a subset
    /// of held payload, including copies queued behind a previous reader.
    pub(in crate::resident) fn sampled_bytes(&self) -> Result<(usize, usize)> {
        match self.state {
            TransferState::Empty => return Ok((0, 0)),
            TransferState::Used if event_complete(self.used)? => return Ok((0, 0)),
            TransferState::Writing | TransferState::Reading => {
                anyhow::bail!("cannot sample an incomplete transfer submission")
            }
            _ => {}
        }
        let pending = if event_complete(self.ready)? {
            0
        } else {
            self.submitted_bytes
        };
        Ok((self.held_bytes, pending))
    }
    pub(in crate::resident) fn enqueue(&mut self, bytes: usize) -> Result<Staged> {
        self.enqueue_sources(&[CopySource::Prepared(bytes)])
    }
    /// Pinned owners must stay immutable through DMA. As before, the slot
    /// waits for its previous reader and the compute stream fills immutable
    /// replica ranges immediately before the next reader.
    pub(in crate::resident) fn enqueue_sources(
        &mut self,
        copies: &[CopySource<'_>],
    ) -> Result<Staged> {
        let plan = CopyLayout::checked(copies, self.device.size(), self.host.1 * 4)?;
        self.begin_write()?;
        let mut offset = 0;
        for &source in copies {
            let len = source.len();
            let src = match source {
                CopySource::Pinned(PinnedRange(data)) => Some(data.as_ptr()),
                CopySource::Prepared(_) => Some(self.host.0.cast::<u8>().cast_const()),
                CopySource::Replica(_) => None,
            };
            if let Some(src) = src {
                // SAFETY: checked device ranges and pinned source slices.
                // Weight owners outlive DMA, and prepare() fences host reuse.
                unsafe {
                    check(hipMemcpyAsync(
                        self.device.0.wrapping_byte_add(offset),
                        src.cast(),
                        len,
                        1,
                        self.stream,
                    ))?;
                }
            }
            offset += len;
        }
        let mut staged = self.finish_write(plan.bytes)?;
        self.submitted_bytes -= plan.local;
        staged.replicas = plan.replicas;
        Ok(staged)
    }
    pub(in crate::resident) fn consume(
        &mut self,
        staged: Staged,
        profile: Option<&RefCell<Profile>>,
        read: impl FnOnce(Span) -> Result<()>,
    ) -> Result<()> {
        ensure!(
            self.state == TransferState::Ready
                && staged.generation == self.generation
                && staged.span.0 == self.device.0,
            "stale transfer batch"
        );
        // Only a synchronized diagnostic waits on the host. Otherwise keep
        // the original GPU-side dependency and overlap. Without this split
        // the next kernel (usually gather_d4) is charged for the upload.
        if let Some(profile) = profile.filter(|p| p.borrow().sync_kernels) {
            let start = Instant::now();
            check(unsafe { hipEventSynchronize(self.ready) })?;
            profile
                .borrow_mut()
                .host("stream.wait_ready", start, self.submitted_bytes);
        }
        check(unsafe { hipStreamWaitEvent(null_mut(), self.ready, 0) })?;
        self.state = TransferState::Reading;
        let result = staged
            .replicas
            .into_iter()
            .try_for_each(|(offset, source)| {
                staged.span.part(offset, source.size()).copy_from(source)
            })
            .and_then(|()| read(staged.span));
        // Even a failed batch may have submitted part of its kernels.
        check(unsafe { hipEventRecord(self.used, null_mut()) })?;
        self.state = TransferState::Used;
        result
    }
}
impl Drop for Transfer {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() && !self.borrowed {
                hipDeviceSynchronize();
                hipStreamDestroy(self.stream);
            }
            for event in [self.ready, self.used] {
                if !event.is_null() {
                    hipEventDestroy(event);
                }
            }
        }
    }
}
