//! Read-only observation of a single complete GGUF verification pass.
//! Only the startup owner holds mappings. No staging on registry switches,
//! and no tensor may be consumed before Model::open_observed returns.
use super::gpu::{HostWeights, StagedWrite};
use crate::plan::{Limits, nemochonk::stream_space};
use anyhow::{Result, ensure};
use spud_format::{Inventory, Tensor, graph::Role};
use spud_reference::Model;
use std::{
    collections::{BTreeMap, VecDeque},
    path::Path,
    time::Instant,
};

#[derive(Default)]
pub(in crate::resident) struct Stage {
    buffers: BTreeMap<u64, HostWeights>,
    pub bytes: u64,
    pub baseline: u64,
    digest: Option<[u8; 32]>,
}
#[derive(Default)]
struct Capture {
    ranges: VecDeque<(u64, u64)>,
    current: Option<StagedWrite>,
    pending: Stage,
}
impl Capture {
    fn feed(&mut self, limits: &Limits, inv: &Inventory, offset: u64, src: &[u8]) -> Result<()> {
        if offset == 0 {
            let mut ranges = Vec::new();
            let mut total = 0u64;
            for t in &inv.tensors {
                if t.role == Role::Expert {
                    total = total
                        .checked_add(t.stored_bytes)
                        .ok_or_else(|| anyhow::anyhow!("expert total"))?;
                    ranges.push((t.offset, t.stored_bytes));
                }
            }
            let (space, baseline) = stream_space(limits, 0)?;
            ensure!(
                total > 0 && total <= space,
                "incomplete host budget for staging"
            );
            self.pending.baseline = baseline;
            ranges.sort_unstable();
            self.ranges = ranges.into();
        }
        while let Some(&(start, len)) = self.ranges.front() {
            let end = start + len; // validated by Shards::new
            let lo = start.max(offset);
            let hi = end.min(offset + src.len() as u64);
            if lo >= hi {
                break;
            }
            if self.current.is_none() {
                ensure!(
                    lo == start && len <= stream_space(limits, self.pending.bytes)?.0,
                    "staging budget changed"
                );
                self.current = Some(StagedWrite::new(usize::try_from(len)?)?);
            }
            let dst = self.current.as_mut().unwrap();
            dst.extend(
                (lo - start) as usize,
                &src[(lo - offset) as usize..(hi - offset) as usize],
            )?;
            if hi < end {
                break;
            }
            let weight = self.current.take().unwrap().finish()?;
            self.pending.buffers.insert(start, weight);
            self.pending.bytes += len;
            self.ranges.pop_front();
        }
        Ok(())
    }
}

impl Stage {
    pub fn open(&mut self, path: &Path, limits: &Limits, explicit: bool) -> Result<Model> {
        let ple = limits.ple.as_deref();
        *self = Self::default();
        if !stream_space(limits, 0).is_ok_and(|(space, _)| space > 0) {
            return Model::open_with_ple(path, ple, false);
        }
        let mut capture = Some(Capture::default());
        let mut seconds = 0.;
        let eligible = |spec: &spud_format::ModelSpec, inv: &Inventory| {
            spec.is_nemochonk()
                && (explicit
                    || (spec.mtp.is_none() && super::weights::quant::MoeSchedule::nano(inv)))
        };
        let model =
            Model::open_observed_if(path, ple, &eligible, &mut |spec, inv, offset, src| {
                if !spec.is_nemochonk() {
                    return;
                }
                if let Some(c) = &mut capture {
                    let start = Instant::now();
                    if let Err(err) = c.feed(limits, inv, offset, src) {
                        eprintln!("Staging skipped: {err}");
                        capture = None;
                    }
                    seconds += start.elapsed().as_secs_f64();
                }
            })?;
        if let Some(c) = capture
            && c.ranges.is_empty()
            && c.pending.bytes > 0
        {
            *self = c.pending;
            self.digest = Some(model.directory_digest);
            eprintln!(
                "GGUF stage {}",
                serde_json::json!({"bytes":self.bytes,"tensors":self.buffers.len(),"copy_and_alloc_s":seconds})
            );
        }
        Ok(model)
    }
    pub fn validate(&mut self, model: &Model) {
        if self.digest != Some(model.directory_digest) {
            *self = Self::default();
        }
    }
    pub fn take(&mut self, [a, b]: [&Tensor; 2]) -> Result<Option<(HostWeights, HostWeights)>> {
        if self.buffers.is_empty() {
            return Ok(None);
        }
        for t in [a, b] {
            ensure!(
                self.buffers
                    .get(&t.offset)
                    .is_some_and(|v| v.len() as u64 == t.stored_bytes),
                "staged tensor mismatch"
            );
        }
        ensure!(a.offset != b.offset);
        self.bytes -= a.stored_bytes + b.stored_bytes;
        Ok(Some((
            self.buffers.remove(&a.offset).unwrap(),
            self.buffers.remove(&b.offset).unwrap(),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires native gfx1201"]
    fn device_staged_writes_are_contiguous_and_complete() -> Result<()> {
        use crate::resident::gpu::FAIL_NEXT_WEIGHT_MAP;
        let _gpu = crate::resident::Gpu::open()?;
        let mut partial = StagedWrite::new(64)?;
        partial.extend(0, &[1; 7])?;
        ensure!(partial.extend(0, &[0; 8]).is_err());
        ensure!(partial.extend(9, &[0; 8]).is_err());
        ensure!(partial.extend(7, &[0; 58]).is_err());
        ensure!(partial.finish().is_err());
        let mut exact = StagedWrite::new(64)?;
        exact.extend(0, &[3; 13])?;
        exact.extend(13, &[9; 51])?;
        let mapped = exact.finish()?;
        ensure!(mapped.pinned() && mapped[..13] == [3; 13] && mapped[13..] == [9; 51]);
        FAIL_NEXT_WEIGHT_MAP.set(true);
        ensure!(StagedWrite::new(64).is_err());
        Ok(())
    }
}
