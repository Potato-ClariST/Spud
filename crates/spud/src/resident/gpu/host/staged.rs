//! Sequential initialization of a device-mapped weight during verification.
use super::*;

pub(in crate::resident) struct StagedWrite {
    storage: WeightBuffer,
    pos: usize,
}

impl StagedWrite {
    pub fn new(bytes: usize) -> Result<Self> {
        Ok(Self {
            storage: WeightBuffer::new(bytes, true)?,
            pos: 0,
        })
    }
    pub fn extend(&mut self, offset: usize, chunk: &[u8]) -> Result<()> {
        ensure!(
            offset == self.pos && chunk.len() <= self.storage.len() - self.pos,
            "noncontiguous staged weight"
        );
        let HostWeights::Mapped(host, _, _) = &mut self.storage.storage else {
            anyhow::bail!("expected mapped weight")
        };
        // SAFETY: the owner is exclusive, input is an independent digest
        // buffer and only the checked, contiguous prefix is initialized.
        unsafe {
            std::ptr::copy_nonoverlapping(
                chunk.as_ptr(),
                host.0.cast::<u8>().add(offset),
                chunk.len(),
            );
        }
        self.pos += chunk.len();
        Ok(())
    }
    pub fn finish(mut self) -> Result<HostWeights> {
        self.storage.complete = self.pos == self.storage.len();
        self.storage.finish()
    }
}
