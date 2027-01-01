//! Ordered asynchronous D2H route publication. The event precedes the expert
//! kernels, so waiting for it cannot drain the following compute work.
use super::*;

pub struct RouteMailbox {
    host: Pinned,
    event: Handle,
    capacity: usize,
    published: Option<usize>,
}

impl RouteMailbox {
    pub fn new(capacity: usize) -> Result<Self> {
        let host = Pinned::new(
            capacity
                .checked_mul(6)
                .context("route mailbox overflow")?
                .div_ceil(4),
        )?;
        let mut event = null_mut();
        check(unsafe { hipEventCreateWithFlags(&mut event, 2) })?;
        Ok(Self {
            host,
            event,
            capacity,
            published: None,
        })
    }
    pub fn publish(&mut self, ids: Span, weights: Span, n: usize) -> Result<()> {
        self.published = None;
        ensure!(n > 0 && n <= self.capacity && n * 2 <= ids.size() && n * 4 <= weights.size());
        // Both source buffers and pinned destination live through the next
        // event, including cancellation and partial enqueue failure.
        unsafe {
            check(hipMemcpyAsync(self.host.0, weights.0, n * 4, 2, null_mut()))?;
            check(hipMemcpyAsync(
                self.host.0.wrapping_byte_add(n * 4),
                ids.0,
                n * 2,
                2,
                null_mut(),
            ))?;
            check(hipEventRecord(self.event, null_mut()))?;
        }
        self.published = Some(n);
        Ok(())
    }
    pub fn receive(&mut self, n: usize) -> Result<&[u8]> {
        ensure!(self.published == Some(n), "unpublished route count");
        self.published = None;
        check(unsafe { hipEventSynchronize(self.event) })?;
        ensure!(
            self.host.data()[..n].iter().all(|v| v.is_finite()),
            "nonfinite MoE routing weights"
        );
        Ok(&self.host.bytes()[n * 4..n * 6])
    }
}
impl Drop for RouteMailbox {
    fn drop(&mut self) {
        unsafe {
            hipStreamSynchronize(null_mut());
            hipEventDestroy(self.event);
        }
    }
}

/// The 256 expert counts of one prompt tile, written by a kernel into mapped
/// memory. Later kernels run while the host waits for the event. A copy
/// command would hold them back for half a millisecond on the copy engine.
pub(in crate::resident) struct CountMailbox {
    host: Pinned,
    device: Span,
    event: Handle,
}

impl CountMailbox {
    pub fn new() -> Result<Self> {
        let (host, device) = Exchange::map(256)?;
        let mut event = null_mut();
        check(unsafe { hipEventCreateWithFlags(&mut event, 2) })?;
        Ok(Self {
            host,
            device,
            event,
        })
    }
    pub fn publish(&self, g: &Gpu, counts: Span) -> Result<()> {
        ensure!(counts.size() >= 1024);
        g.launch(
            c"prompt_publish",
            1,
            256,
            &mut [counts.into(), self.device.into()],
        )?;
        check(unsafe { hipEventRecord(self.event, null_mut()) })
    }
    pub fn receive(&mut self) -> Result<[u32; 256]> {
        check(unsafe { hipEventSynchronize(self.event) })?;
        let values = &self.host.data()[..256];
        Ok(std::array::from_fn(|i| values[i].to_bits()))
    }
}
impl Drop for CountMailbox {
    fn drop(&mut self) {
        unsafe {
            hipStreamSynchronize(null_mut());
            hipEventDestroy(self.event);
        }
    }
}
