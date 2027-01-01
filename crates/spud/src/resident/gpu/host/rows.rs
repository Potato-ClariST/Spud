use super::*;
/// CPU storage for synchronous transfers only. Async DMA and GPU-visible
/// aliases always require a real Pinned owner.
pub(in crate::resident) enum HostRows {
    Pinned(Pinned),
    Pageable(Vec<f32>),
}

impl HostRows {
    pub(in crate::resident) fn new(n: usize) -> Result<Self> {
        match Pinned::try_new(n)? {
            Some(buffer) => Ok(Self::Pinned(buffer)),
            None => {
                let mut data = Vec::new();
                data.try_reserve_exact(n).context("allocating host rows")?;
                data.resize(n, 0.);
                Ok(Self::Pageable(data))
            }
        }
    }

    pub(in crate::resident) fn data(&mut self) -> &mut [f32] {
        match self {
            Self::Pinned(buffer) => buffer.data(),
            Self::Pageable(data) => data,
        }
    }

    pub(in crate::resident) fn bytes(&mut self) -> &mut [u8] {
        let data = self.data();
        // Exclusive borrow of initialized f32 storage. All bit patterns are valid.
        unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), size_of_val(data)) }
    }

    pub(in crate::resident) fn allocation(&self) -> Result<(u64, u64)> {
        match self {
            Self::Pinned(p) => Ok((p.allocated_bytes()?, 0)),
            Self::Pageable(v) => Ok((0, size_of_val(v.as_slice()) as u64)),
        }
    }
}
