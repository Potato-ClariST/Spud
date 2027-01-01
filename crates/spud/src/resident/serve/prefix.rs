use super::*;
// KV and completed index groups are append-only up to the restored position.
// The live cursor can include generated tokens. The snapshot just before the
// last prompt token also supports exact retries without caching any logits.
pub(super) struct Prefix {
    pub(super) tools: bool,
    pub(super) ids: Vec<u32>,
    pub(super) live: Cursor,
    pub(super) snapshot: Checkpoint,
    pub(super) draft_snapshot: Option<Vec<u8>>,
    pub(super) prompt_heat: Option<residency::Heat>,
}

impl Worker {
    pub(super) fn draft_checkpoint(&self) -> Result<Option<Vec<u8>>> {
        #[cfg(feature = "dflash-eval")]
        if let Some(flash) = &self.flash {
            return flash.checkpoint().map(Some);
        }
        self.draft.as_ref().map(Mtp::checkpoint).transpose()
    }

    pub(super) fn restore_draft(&self, bytes: Option<&[u8]>) -> Result<()> {
        #[cfg(feature = "dflash-eval")]
        if let Some(flash) = &self.flash {
            return flash.restore(bytes);
        }
        if let Some(draft) = &self.draft {
            draft.restore(bytes)?;
        }
        Ok(())
    }

    pub(super) fn resume(&mut self, prompt: &[u32]) -> Result<Cursor> {
        if let Some(prefix) = self.prefix.take() {
            if prefix.ids.len() < prompt.len() && prompt.starts_with(&prefix.ids) {
                return Ok(prefix.live);
            }
            let n = prefix.snapshot.cursor.pos;
            if n < prompt.len() && prompt.starts_with(&prefix.ids[..n]) {
                self.rt.heat = prefix.prompt_heat;
                self.restore_draft(prefix.draft_snapshot.as_deref())?;
                return self.rt.cache.restore(&prefix.snapshot);
            }
        }
        self.rt.cache.mutable().clear()?;
        self.restore_draft(None)?;
        Ok(Cursor::START)
    }
}

// Only skip a complete hidden span when the client supplied an empty
// assistant reasoning slot and every visible token matches, including EOS.
pub(super) fn restore_reasoning(
    prompt: &mut Vec<u32>,
    live: &[u32],
    max: usize,
    whitespace: impl Fn(u32) -> bool,
) -> bool {
    use crate::chat::{IM_END, START, THINK, THINK_END};
    let (mut i, mut j) = (0, 0);
    while i < live.len() {
        if prompt.get(j) != Some(&live[i]) {
            return false;
        }
        if live[i] == THINK && prompt.get(j + 1) == Some(&THINK_END) {
            i += 1;
            while i < live.len() && live[i] != THINK_END {
                if matches!(live[i], START | IM_END | THINK) {
                    return false;
                }
                i += 1;
            }
            if i == live.len() {
                return false;
            }
            j += 1;
        }
        let closed = live[i] == THINK_END;
        i += 1;
        j += 1;
        // The encoder trims leading assistant whitespace. Preserve exact
        // stored token IDs only if the remaining visible suffix matches.
        if closed {
            while i < live.len() && prompt.get(j) != Some(&live[i]) && whitespace(live[i]) {
                i += 1;
            }
        }
    }
    if i == j || prompt.get(j) != Some(&IM_END) || prompt.len() + i - j > max {
        return false;
    }
    prompt.splice(..j, live.iter().copied());
    true
}
