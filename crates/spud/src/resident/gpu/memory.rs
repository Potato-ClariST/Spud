use super::*;
#[derive(Clone, Copy)]
pub struct Span(pub(super) Handle, pub(super) usize);
impl Span {
    /// # Safety
    /// The range must refer to a live allocation for every GPU access.
    /// Synthetic addresses may only be used for pure layout calculations.
    pub(in crate::resident) unsafe fn from_addr(addr: u64, len: usize) -> Self {
        Self(addr as Handle, len)
    }
    pub fn part(self, start: usize, len: usize) -> Self {
        assert!(start <= self.1 && len <= self.1 - start);
        Self(self.0.wrapping_byte_add(start), len)
    }
    pub fn floats(self, start: usize, len: usize) -> Self {
        self.part(
            start.checked_mul(4).expect("invalid float offset"),
            len.checked_mul(4).expect("invalid float length"),
        )
    }
    pub fn size(self) -> usize {
        self.1
    }
    pub fn clear(self) -> Result<()> {
        check(unsafe { hipMemset(self.0, 0, self.1) })
    }
    /// Both spans are device allocations owned by the same ordered runtime.
    pub fn copy_from(self, src: Span) -> Result<()> {
        ensure!(self.1 == src.1 && (self.0 as usize).abs_diff(src.0 as usize) >= self.1);
        check(unsafe { hipMemcpyAsync(self.0, src.0, self.1, 3, null_mut()) })
    }
    pub fn upload<T: Plain>(self, x: &[T]) -> Result<()> {
        let n = size_of_val(x);
        ensure!(n <= self.1, "device upload overflow");
        check(unsafe { hipMemcpy(self.0, x.as_ptr().cast(), n, 1) })
    }
    pub fn read<T: Plain>(self, x: &mut [T]) -> Result<()> {
        let n = size_of_val(x);
        ensure!(n <= self.1, "device download overflow");
        check(unsafe { hipMemcpy(x.as_mut_ptr().cast(), self.0, n, 2) })
    }
}
pub trait Plain: Copy {}
impl Plain for f32 {}
impl Plain for u32 {}
impl Plain for u64 {}
impl Plain for u8 {}
impl From<Span> for u64 {
    fn from(s: Span) -> Self {
        s.0 as u64
    }
}

impl Gpu {
    pub fn alloc(&mut self, len: usize) -> Result<Span> {
        let total = self
            .bytes
            .checked_add(len)
            .context("allocation counter overflow")?;
        let mut ptr = null_mut();
        check(unsafe { hipMalloc(&mut ptr, len) })
            .with_context(|| format!("allocating {len} GPU bytes"))?;
        self.allocations.push(Span(ptr, len));
        self.bytes = total;
        Ok(Span(ptr, len))
    }
    /// Every fixed allocation in load order, for read-only diagnostics.
    pub(in crate::resident) fn allocations(&self) -> &[Span] {
        &self.allocations
    }
    pub(in crate::resident) fn dynamic_pool(&self) -> Option<Span> {
        self.dynamic_pool
    }

    // Keep request-local storage separate from the fixed plan and its allocations.
    pub(in crate::resident) fn try_dynamic_pool(&mut self, len: usize) -> Result<bool> {
        ensure!(self.dynamic_pool.is_none() && len > 0);
        let mut ptr = null_mut();
        // SAFETY: HIP writes one pointer. Only a successful allocation is owned.
        match unsafe { hipMalloc(&mut ptr, len) } {
            HIP_ERROR_OUT_OF_MEMORY => return Ok(false),
            code => check(code)?,
        }
        self.dynamic_pool = Some(Span(ptr, len));
        Ok(true)
    }

    // The caller must withdraw all loan views and fence compute and copy streams.
    pub(in crate::resident) fn release_dynamic_pool(&mut self) -> Result<()> {
        if let Some(pool) = self.dynamic_pool.take() {
            // SAFETY: this is the original allocation, removed from its sole owner.
            check(unsafe { hipFree(pool.0) })?;
        }
        Ok(())
    }

    pub fn versions(&self, state: Span) -> Result<[Argument; 8]> {
        let Some((live, rows)) = self.window else {
            return Ok([Argument::Buffer(0); 8]);
        };
        let offset = u64::from(state)
            .checked_sub(live.into())
            .context("invalid cache view")? as usize;
        ensure!(offset <= live.size() && state.size() <= live.size() - offset);
        if self.policy.delta_tails.is_some() {
            const REC: usize = 30 << 21;
            const FACTORS: usize = 6176 * 4;
            if offset < REC {
                ensure!(offset.is_multiple_of(1 << 21) && state.size() == 1 << 21);
                let mut args = rows.map(|row| row.part((offset >> 21) * FACTORS, FACTORS).into());
                // Compact records use up to four rows. Full images always
                // supply eight non-null pointers, including the unused ones.
                args[4] = Argument::Buffer(0);
                return Ok(args);
            }
            return Ok(rows.map(|row| row.part(30 * FACTORS + offset - REC, state.size()).into()));
        }
        Ok(rows.map(|row| row.part(offset, state.size()).into()))
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        // Drain launches on early error as well as normal exit.
        let _ = self.sync();
        let _ = self.release_dynamic_pool();
        for span in self.allocations.drain(..) {
            unsafe {
                hipFree(span.0);
            }
        }
    }
}
