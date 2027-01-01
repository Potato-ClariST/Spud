//! Preserve a long tool conversation across a short, unrelated background
//! request. All temporary device storage comes from unoccupied cache tails.
use super::{Prefix, Worker, residency::Heat};
use crate::resident::{Cache, Span};
use anyhow::{Result, ensure};

pub(super) struct SavedConversation {
    prefix: Prefix,
    heat: Option<Heat>,
    draft: Option<Vec<u8>>,
    end: usize,
}

// The two requests both start at row zero. Only the intersection can
// be overwritten. Put its backup immediately after the longer range.
fn transfer_rows(cache: &Cache, live: usize, end: usize, restore: bool) -> Result<()> {
    let rows = live.min(end);
    let width = cache.values.row_bytes();
    let offset = live.max(end) * width;
    let groups = rows / 4 * 512;
    let stride = cache.ctx / 4 * 512;
    ensure!(live + end <= cache.ctx);
    for (i, &kv) in cache.kv.iter().enumerate() {
        transfer(
            kv.part(0, rows * width),
            kv.part(offset, rows * width),
            restore,
        )?;
        if groups != 0 {
            let layer = cache.blocks().part(i * stride, stride);
            transfer(
                layer.part(0, groups),
                layer.part(stride - groups, groups),
                restore,
            )?;
        }
    }
    Ok(())
}

fn transfer(active: Span, backup: Span, restore: bool) -> Result<()> {
    if restore {
        active.copy_from(backup)
    } else {
        backup.copy_from(active)
    }
}

fn state_fits(cache: &Cache, used: usize) -> bool {
    cache.ctx.saturating_sub(used) * cache.values.row_bytes() * cache.kv.len()
        >= cache.mutable().size()
}

// The verifier can rotate the mutable image. Resolve the current destination
// again on restore. No saved pointer may alias a spare verifier image.
fn transfer_state(cache: &Cache, used: usize, restore: bool) -> Result<()> {
    let offset = used * cache.values.row_bytes();
    let mut done = 0;
    for &kv in &cache.kv {
        let bytes = (kv.size() - offset).min(cache.mutable().size() - done);
        transfer(
            cache.mutable().part(done, bytes),
            kv.part(offset, bytes),
            restore,
        )?;
        done += bytes;
        if done == cache.mutable().size() {
            break;
        }
    }
    ensure!(done == cache.mutable().size());
    Ok(())
}

impl Worker {
    fn fence_draft(&self) -> Result<()> {
        if let Some(mtp) = &self.draft {
            mtp.fence_refresh()?;
        }
        Ok(())
    }
    pub(super) fn recover_request(&mut self, saved: Option<SavedConversation>) -> Result<()> {
        let refresh = self.fence_draft();
        let drained = self.rt.drain_inflight();
        refresh?;
        drained?;
        self.rt.recall()?;
        self.rt.release_dynamic(0)?;
        ensure!(!self.moving, "interrupted expert permutation");
        self.rt.route_counts = None;
        if let Some(saved) = saved {
            self.rt.heat = None;
            self.restore_after_auxiliary(saved)?;
        } else if self.prefix.is_none() {
            // A failed terminal write may follow a successful restore.
            self.rt.heat = None;
        }
        Ok(())
    }

    pub(super) fn save_for_auxiliary(
        &mut self,
        n: usize,
        limit: usize,
    ) -> Result<Option<SavedConversation>> {
        // DFlash also owns a rolling feature cache outside the KV backup.
        #[cfg(feature = "dflash-eval")]
        if self.flash.is_some() {
            return Ok(None);
        }
        let Some(prefix) = &self.prefix else {
            return Ok(None);
        };
        let live = prefix.live.pos;
        let end = n + limit;
        // A prefix match is impossible here. Restrict the prefill to one
        // streamed tile so a prior expert permutation cannot move any row
        // between CPU and GPU precision. Decode uses device routing.
        if !prefix.tools
            || prefix.snapshot.cursor.pos < 1023
            || !(129..1024).contains(&n)
            || n - 1 > self.rt.tile
            || limit > 4096
            || self.rt.stream.is_none()
            || self.rt.routing.is_none()
            || self.rt.cache.basin.is_some()
            || !state_fits(&self.rt.cache, live + end)
        {
            return Ok(None);
        }
        self.fence_draft()?;
        self.rt.recall()?;
        ensure!(self.rt.route_counts.is_none());
        let draft = self.draft_checkpoint()?;
        transfer_rows(&self.rt.cache, live, end, false)?;
        transfer_state(&self.rt.cache, live + end, false)?;
        if let Some(mtp) = &self.draft {
            transfer_rows(mtp.cache(), live, end, false)?;
        }
        Ok(Some(SavedConversation {
            prefix: self.prefix.take().unwrap(),
            heat: self.rt.heat.take(),
            draft,
            end,
        }))
    }

    pub(super) fn restore_after_auxiliary(&mut self, saved: SavedConversation) -> Result<()> {
        #[cfg(test)]
        ensure!(!self.fail_restore, "injected auxiliary restore failure");
        self.fence_draft()?;
        let live = saved.prefix.live.pos;
        ensure!(self.rt.loan.is_none() && self.rt.heat.is_none());
        transfer_rows(&self.rt.cache, live, saved.end, true)?;
        transfer_state(&self.rt.cache, live + saved.end, true)?;
        if let Some(mtp) = &self.draft {
            transfer_rows(mtp.cache(), live, saved.end, true)?;
        }
        self.restore_draft(saved.draft.as_deref())?;
        self.rt.gpu.sync()?;
        self.rt.heat = saved.heat;
        self.prefix = Some(saved.prefix);
        Ok(())
    }
}
