use super::*;
#[derive(serde::Serialize)]
pub(in crate::resident) struct ReadJob {
    pub(super) tokens: usize,
    pub(super) pages: u64,
    pub(super) lanes_s: f64,
    pub(super) work_s: f64,
    pub(super) join_s: f64,
}

pub(super) type Rows = [u64; 16];
pub(super) struct Pending {
    pub(super) rows: Arc<[Rows]>,
    pub(super) cancel: Arc<AtomicBool>,
    pub(super) done: mpsc::Receiver<(Reader, Result<Vec<f32>>)>,
}

/// One reader and one cache for both demand reads and prompt lookahead.
/// Only the reader moves to a worker. HIP and the committed cursor stay on
/// the inference thread. A cancelled request cannot supply the next prompt.
pub struct Pipeline {
    pub(super) idle: Option<Reader>,
    pub(super) pending: Option<Pending>,
    pub(in crate::resident) join_wait: std::time::Duration,
}

impl Pipeline {
    pub fn new(reader: Reader) -> Self {
        Self {
            idle: Some(reader),
            join_wait: Default::default(),
            pending: None,
        }
    }

    pub fn reader(&mut self) -> &mut Reader {
        self.idle.as_mut().expect("PLE reader in flight")
    }

    pub fn prefetch(&mut self, pool: &rayon::ThreadPool, rows: Vec<Rows>) {
        let mut reader = self.idle.take().expect("duplicate PLE prefetch");
        let (tx, done) = mpsc::sync_channel(1);
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let rows: Arc<[Rows]> = rows.into();
        let work = rows.clone();
        pool.spawn(move || {
            let result = (|| {
                let start = Instant::now();
                let pages = reader.reads;
                let io = reader.wait_ns;
                let mut values = std::mem::take(&mut reader.staging);
                let len = work.len() * 2048;
                if len > values.capacity() {
                    // Release a smaller tile before growing, including grouped prefill.
                    values = Vec::new();
                    values.try_reserve_exact(len)?;
                }
                values.resize(len, 0.);
                reader.read_rows(&work, &mut values, || Ok(!stop.load(Ordering::Relaxed)))?;
                if let Some(log) = &mut reader.jobs {
                    log.push(ReadJob {
                        tokens: work.len(),
                        pages: reader.reads - pages,
                        lanes_s: (reader.wait_ns - io) as f64 * 1e-9,
                        work_s: start.elapsed().as_secs_f64(),
                        join_s: 0.,
                    });
                }
                Ok(values)
            })();
            let _ = tx.send((reader, result));
        });
        self.pending = Some(Pending { rows, cancel, done });
    }

    pub fn take(&mut self, rows: &[Rows]) -> Result<Option<Vec<f32>>> {
        self.take_polled(rows, || Ok(()))
    }

    pub fn take_polled(
        &mut self,
        rows: &[Rows],
        mut poll: impl FnMut() -> Result<()>,
    ) -> Result<Option<Vec<f32>>> {
        let Some(pending) = self.pending.take() else {
            return Ok(None);
        };
        let matches = rows == pending.rows.as_ref();
        // A cold first tile may spend most of its time waiting here. On
        // cancellation, stop issuing batches and reclaim the sole reader
        // before propagating the original disconnect or memory error.
        let mut status = Ok(());
        let start = Instant::now();
        let (reader, result) = loop {
            if !matches || status.is_err() {
                pending.cancel.store(true, Ordering::Relaxed);
                break pending.done.recv()?;
            }
            match pending
                .done
                .recv_timeout(std::time::Duration::from_millis(10))
            {
                Ok(done) => break done,
                Err(mpsc::RecvTimeoutError::Timeout) => status = poll(),
                Err(e) => return Err(e.into()),
            }
        };
        let joined = start.elapsed();
        self.join_wait += joined;
        let mut reader = reader;
        if matches
            && result.is_ok()
            && let Some(last) = reader.jobs.as_mut().and_then(|log| log.last_mut())
        {
            last.join_s = joined.as_secs_f64();
        }
        self.idle = Some(reader);
        if status.is_err() || !matches {
            match result {
                Ok(values) => self.recycle(values),
                Err(e) => {
                    status?;
                    return Err(e);
                }
            }
            status?;
            return Ok(None);
        }
        result.map(Some)
    }

    pub fn recycle(&mut self, values: Vec<f32>) {
        self.reader().staging = values;
    }

    pub fn drain(&mut self) -> Result<()> {
        let pending = self.take(&[]);
        // A disconnected sender may have dropped the only reader. Fail
        // cleanup on this and subsequent attempts so the worker retires.
        let drained = self
            .idle
            .as_mut()
            .context("PLE reader missing after prefetch")
            .and_then(Reader::drain);
        pending.and(drained)
    }
}

impl crate::resident::Runtime {
    /// An abandoned tile may still have both lookahead reads and device
    /// copies in flight. Always fence the device even if reader recovery fails.
    pub(in crate::resident) fn drain_inflight(&mut self) -> Result<()> {
        let reads = self.ple.as_mut().map_or(Ok(()), Pipeline::drain);
        let device = self.gpu.sync();
        reads.and(device)
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        if self.pending.is_some() {
            let _ = self.take(&[]);
        }
    }
}
