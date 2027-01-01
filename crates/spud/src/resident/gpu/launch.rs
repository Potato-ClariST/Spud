use super::*;
// Generated from all linked AMDGPU code objects. Dynamic kernel families
// share the same checked representation as named launches.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) enum Unit {
    Core,
    Vision,
    Mmq,
    Dense,
    Quants,
}
#[cfg(not(test))]
include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
#[cfg(test)]
include!(concat!(env!("OUT_DIR"), "/test-kernels.rs"));

// A static C string has one immutable extent for its entire lifetime.
// Index by low address bits but compare the full address before reuse.
// Collisions go through the generated, exact name match. No device
// handles are shared between workers or carried across a model swap.
pub(super) struct SymbolIndex<const N: usize>(Box<[std::cell::Cell<(usize, usize)>]>);
impl<const N: usize> Default for SymbolIndex<N> {
    fn default() -> Self {
        Self(vec![std::cell::Cell::new((0, 0)); N].into_boxed_slice())
    }
}
impl<const N: usize> SymbolIndex<N> {
    #[inline]
    pub(super) fn resolve(&self, name: &'static CStr) -> Result<usize> {
        let address = name.as_ptr().addr();
        let slot = &self.0[address % N];
        let (cached, index) = slot.get();
        if cached == address {
            return Ok(index);
        }
        let index = kernel_index(name)?;
        slot.set((address, index));
        Ok(index)
    }
}

#[derive(Copy, Clone)]
pub(super) struct KernelSpec {
    pub(super) name: &'static CStr,
    pub(super) signature: &'static [u8],
    pub(super) max: usize,
    pub(super) waves: u32,
    pub(super) lds: u32,
    pub(super) unit: Unit,
}

#[derive(Copy, Clone)]
pub(in crate::resident) enum Argument {
    Buffer(u64),
    U32(u32),
    U64(u64),
}
impl From<Span> for Argument {
    fn from(v: Span) -> Self {
        Self::Buffer(v.into())
    }
}
impl From<u32> for Argument {
    fn from(v: u32) -> Self {
        Self::U32(v)
    }
}
impl KernelSpec {
    // Check the exact ABI while lowering each launch argument only once.
    pub(super) fn prepare(self, threads: usize, args: &mut [Argument]) -> Result<[Handle; 16]> {
        ensure!(
            threads > 0
                && threads <= self.max
                && (self.waves == 0 || threads == 32 * self.waves as usize),
            "invalid block geometry"
        );
        ensure!(
            args.len() == self.signature.len(),
            "expected {} arguments, got {}",
            self.signature.len(),
            args.len()
        );
        let mut pointers = [null_mut(); 16];
        ensure!(args.len() <= pointers.len(), "too many launch arguments");
        for (i, (arg, &ty)) in args.iter_mut().zip(self.signature).enumerate() {
            pointers[i] = match (arg, ty) {
                (Argument::Buffer(v), b'p') | (Argument::U64(v), b'q') => {
                    std::ptr::from_mut(v).cast()
                }
                (Argument::U32(v), b'u') => std::ptr::from_mut(v).cast(),
                _ => anyhow::bail!("argument {i} must match ABI kind {}", ty as char),
            };
        }
        Ok(pointers)
    }
}

/// Isolate a consecutive set of intervals. Drain earlier, unrelated work
/// once before starting. Each mark is one completion fence, even when a
/// group uses both asynchronous transfer slots and many kernel launches.
pub(in crate::resident) struct GroupClock<'a> {
    pub(super) gpu: &'a Gpu,
    pub(super) start: Option<(Instant, u64)>,
}

impl GroupClock<'_> {
    pub fn mark(&mut self, name: &str) -> Result<()> {
        if let Some((start, before)) = self.start {
            let submitted = Instant::now();
            self.gpu.sync()?;
            let done = Instant::now();
            let mut profile = self.gpu.diagnostics.profile.as_ref().unwrap().borrow_mut();
            let launches = profile.launches;
            profile.interval(name, start, submitted, done, launches - before);
            self.start = Some((Instant::now(), launches));
        }
        Ok(())
    }
}

impl Gpu {
    #[inline]
    pub(in crate::resident) fn label(&self, name: &'static CStr) -> &'static str {
        if cfg!(test)
            || self.diagnostics.profile.is_some()
            || self.diagnostics.submissions.is_some()
        {
            name.to_str().expect("ASCII kernel symbol")
        } else {
            ""
        }
    }
    pub fn launch(
        &self,
        name: &'static CStr,
        blocks: usize,
        threads: usize,
        args: &mut [Argument],
    ) -> Result<()> {
        self.launch_named(name, self.label(name), blocks, threads, args)
    }
    pub fn timer(&self) -> Option<Instant> {
        (self.diagnostics.profile.is_some() || self.diagnostics.host_costs.is_some())
            .then(Instant::now)
    }
    pub fn group_clock(&self, rows: usize) -> Result<GroupClock<'_>> {
        let mut start = None;
        if let Some(profile) = &self.diagnostics.profile
            && rows >= 128
        {
            let p = profile.borrow();
            if p.sync_groups {
                self.sync()?;
                start = Some((Instant::now(), p.launches));
            }
        }
        Ok(GroupClock { gpu: self, start })
    }
    pub fn record(&self, name: &str, start: Option<Instant>, bytes: usize) {
        if let (Some(p), Some(t)) = (&self.diagnostics.host_costs, start) {
            p.borrow_mut().host(name, t, bytes);
        }
        if let (Some(p), Some(t)) = (&self.diagnostics.profile, start) {
            p.borrow_mut().host(name, t, bytes);
        }
    }
    pub fn download<T: Plain>(&self, label: &str, src: Span, x: &mut [T]) -> Result<()> {
        let start = self.timer();
        src.read(x)?;
        self.record(label, start, size_of_val(x));
        Ok(())
    }
    pub fn upload<T: Plain>(&self, label: &str, dst: Span, x: &[T]) -> Result<()> {
        let start = self.timer();
        dst.upload(x)?;
        #[cfg(test)]
        if let Some(trace) = self.trace.borrow_mut().as_mut() {
            trace.upload(dst.part(0, size_of_val(x)))?;
        }
        self.record(label, start, size_of_val(x));
        Ok(())
    }
    pub fn launch_named(
        &self,
        name: &'static CStr,
        label: &str,
        blocks: usize,
        threads: usize,
        args: &mut [Argument],
    ) -> Result<()> {
        self.grid(name, label, [blocks, 1], threads, args)
    }
    pub fn grid(
        &self,
        name: &'static CStr,
        label: &str,
        dims: [usize; 2],
        threads: usize,
        args: &mut [Argument],
    ) -> Result<()> {
        self.grid_on(self.capture.get(), name, label, dims, threads, args)
    }
    pub(super) fn grid_on(
        &self,
        stream: Handle,
        name: &'static CStr,
        label: &str,
        [blocks, rows]: [usize; 2],
        threads: usize,
        args: &mut [Argument],
    ) -> Result<()> {
        #[cfg(test)]
        if let Some(trace) = self.trace.borrow_mut().as_mut() {
            ensure!(stream.is_null(), "trace requires one ordered stream");
            trace.kernel(name, [blocks, rows], threads, args);
        }
        let [blocks, rows] = grid_dimensions([blocks, rows])?;
        let index = self.symbols.resolve(name)?;
        let spec = KERNELS[index];
        let func = self.kernels[index];
        ensure!(!func.is_null(), "kernel outside loaded unit {name:?}");
        let mut pointers = spec
            .prepare(threads, args)
            .with_context(|| format!("invalid launch {name:?}"))?;
        let (x, y) = if spec.waves == 0 {
            (threads as u32, 1)
        } else {
            (32, spec.waves)
        };
        #[cfg(test)]
        let launches = if self.diagnostics.repeat.contains(&label) {
            4
        } else {
            self.diagnostics.mmq_repeats
        };
        #[cfg(not(test))]
        let launches = 1;
        // Exclude earlier copies, events and other queued work from this
        // kernel's interval. Per-launch fences are diagnostic only.
        if self.diagnostics.sync_kernel_costs {
            check(unsafe { hipStreamSynchronize(stream) })?;
        }
        let start = (self.diagnostics.profile.is_some() || self.diagnostics.submissions.is_some())
            .then(Instant::now);
        for _ in 0..launches {
            // Only the compute stream is fenced by the diagnostic readback.
            let stamp = if let Some(probe) = self
                .diagnostics
                .verify_costs
                .as_ref()
                .or(self.diagnostics.prefill_costs.as_ref())
                && stream.is_null()
                && probe.borrow().sampling()
            {
                probe.borrow_mut().start(name, stream)?
            } else {
                None
            };
            check(unsafe {
                hipModuleLaunchKernel(
                    func,
                    blocks,
                    rows,
                    1,
                    x,
                    y,
                    1,
                    spec.lds,
                    stream,
                    pointers.as_mut_ptr(),
                    null_mut(),
                )
            })
            .with_context(|| format!("launching {name:?}"))?;
            if let Some((func, addr)) = stamp {
                verify_costs::stamp(func, addr, stream)?;
            }
        }
        if let (Some(costs), Some(start)) = (&self.diagnostics.submissions, start) {
            let elapsed = start.elapsed();
            let wait = if self.diagnostics.sync_kernel_costs {
                check(unsafe { hipStreamSynchronize(stream) })?;
                start.elapsed() - elapsed
            } else {
                Default::default()
            };
            costs.borrow_mut().record(
                name.to_str().unwrap_or("<unknown>"),
                label,
                launches,
                elapsed,
                wait,
            );
        }
        if let (Some(p), Some(start)) = (&self.diagnostics.profile, start) {
            let submitted = Instant::now();
            let mut p = p.borrow_mut();
            if p.sync_kernels {
                // Time the submitted stream. A device fence also waits for
                // unrelated expert uploads on the nonblocking copy streams.
                check(unsafe { hipStreamSynchronize(stream) })?;
            }
            p.kernel(name, label, launches, start, submitted);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn kernel_spec(name: &CStr) -> Result<KernelSpec> {
    Ok(KERNELS[kernel_index(name)?])
}
pub(super) fn grid_dimensions([blocks, rows]: [usize; 2]) -> Result<[u32; 2]> {
    ensure!(
        blocks > 0 && (1..=65535).contains(&rows),
        "invalid launch grid"
    );
    Ok([u32::try_from(blocks)?, u32::try_from(rows)?])
}

// Each resident device owns its own module handles. Resolve all symbols
// once so that the generated index directly selects a validated function.
pub(super) fn load_kernels(device: &Device, dense: bool) -> Result<[Handle; KERNEL_COUNT]> {
    let mut handles = [null_mut(); KERNEL_COUNT];
    for (slot, spec) in handles.iter_mut().zip(&KERNELS) {
        if (spec.unit == Unit::Dense && !dense) || (spec.unit == Unit::Vision && dense) {
            continue;
        }
        let module = match spec.unit {
            Unit::Core => device.module(),
            Unit::Dense => device.dense_module(),
            Unit::Vision => device.vision_module(),
            Unit::Mmq => device.mmq_module(),
            Unit::Quants => device.quants_module(),
        };
        check(unsafe { hipModuleGetFunction(slot, module, spec.name.as_ptr()) })
            .with_context(|| format!("loading {:?}", spec.name))?;
        ensure!(!slot.is_null(), "null HIP function for {:?}", spec.name);
    }
    Ok(handles)
}
