use super::*;
// IDs fit in 31 bits. The first tag's high bit is the next victim when
// both ways are valid. No new bytes are charged to either cache.
pub(super) const WAY: u32 = 1 << 31;
pub(super) const EMPTY: u32 = WAY - 1;
const _: () = assert!(ROWS < EMPTY as u64);
pub(super) fn lookup(tags: &[u32], key: u32) -> Option<usize> {
    let base = key as usize % (tags.len() / 2) * 2;
    if tags[base] & EMPTY == key {
        Some(base)
    } else if tags[base + 1] == key {
        Some(base + 1)
    } else {
        None
    }
}
pub(super) fn recent(tags: &mut [u32], slot: usize) {
    let tag = &mut tags[slot & !1];
    *tag = (*tag & EMPTY) | if slot.is_multiple_of(2) { WAY } else { 0 };
}
pub(super) fn touch(tags: &mut [u32], key: u32) -> bool {
    if let Some(slot) = lookup(tags, key) {
        recent(tags, slot);
        true
    } else {
        false
    }
}
pub(super) fn install_tag(tags: &mut [u32], key: u32) -> usize {
    let base = key as usize % (tags.len() / 2) * 2;
    let slot = if tags[base] & EMPTY == EMPTY {
        base
    } else if tags[base + 1] == u32::MAX {
        base + 1
    } else {
        base + (tags[base] >> 31) as usize
    };
    tags[slot] = key;
    recent(tags, slot);
    slot
}
