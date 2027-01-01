//! Byte-oriented replica placement for independent pools. The caller
//! supplies actual allocation sizes and an aligned end for each pool.

#[cfg(feature = "matrix-trial")]
pub(crate) mod verification;

// Interleave layer sizes, starting with large classes so even the short
// index tails have room for a large expert. A deterministic sequence from
// the high end preserves addresses across refreshes and advancing prefixes.
pub(crate) fn slot_pattern(widths: &[usize]) -> Vec<usize> {
    let mut counts = std::collections::BTreeMap::new();
    for &w in widths {
        *counts.entry(w).or_insert(0usize) += 1;
    }
    let mut pattern = Vec::with_capacity(widths.len());
    while pattern.len() < widths.len() {
        for (&w, left) in counts.iter_mut().rev() {
            if *left > 0 {
                pattern.push(w);
                *left -= 1;
            }
        }
    }
    pattern
}

pub(crate) fn mixed_offsets(
    size: usize,
    keep: usize,
    widths: &[usize],
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut end = size;
    widths.iter().cycle().map_while(move |&width| {
        end = end.checked_sub(width)?;
        (end >= keep && width > 0).then_some((end, width))
    })
}

/// Preserve the complete patterned slots. When only the next size class
/// would cross the live prefix, use any smaller classes that still fit.
/// The fragment may change on refresh, so consumers must match by both
/// address and size before retaining a copy.
pub(crate) fn packed_offsets(
    size: usize,
    keep: usize,
    widths: &[usize],
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut regular = mixed_offsets(size, keep, widths).fuse();
    let mut end = size;
    std::iter::from_fn(move || {
        if let Some(slot) = regular.next() {
            end = slot.0;
            return Some(slot);
        }
        let remaining = end.checked_sub(keep)?;
        let min = *widths.iter().min()?;
        if min == 0 || min > remaining {
            return None;
        }
        // Choose the largest class that still leaves room for the
        // maximum number of smaller replicas. No extra device memory.
        let limit = min + remaining % min;
        let width = widths.iter().copied().filter(|&w| w <= limit).max()?;
        end -= width;
        Some((end, width))
    })
}

/// Permit a single earlier permanent exchange under high link pressure.
/// The read counter is logical demand, not a PCIe hardware measurement.
/// Charge both directions of a complete permanent replacement. The caller
/// still requires a committed boundary and sufficient remaining output.
#[cfg(feature = "hip")]
pub(crate) fn promotion_due(window: usize, rows: usize, mapped: usize, resident: usize) -> bool {
    window != 0 && rows >= window && resident > 0 && mapped / 2 >= resident
}

/// Carve a bounded working set from existing loan slots, never from the
/// protected prefix. Per-layer byte requirements come from the adapter.
/// Zero denotes a layer without mapped weights or an unsupported encoding.
/// Prefer exact classes and leave the front of each pool stable for reuse.
pub(crate) fn window_slots(
    sizes: &[usize],
    required: &[usize],
    budget: usize,
    ways: usize,
) -> Vec<Option<usize>> {
    let mut owners = vec![None; sizes.len()];
    let mut free = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for (idx, &bytes) in sizes.iter().enumerate() {
        free.entry(bytes).or_default().push(idx);
    }
    let mut remaining = budget.min(sizes.len());
    for _ in 0..ways {
        for (layer, &bytes) in required.iter().enumerate() {
            if remaining == 0 {
                return owners;
            }
            if bytes != 0
                && let Some(idx) = free.get_mut(&bytes).and_then(Vec::pop)
            {
                owners[idx] = Some(layer);
                remaining -= 1;
            }
        }
    }
    owners
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_set_is_bounded_and_respects_layer_layouts() {
        let sizes = [17, 23, 17, 17, 23, 17, 23, 17, 23];
        for budget in 0..=12 {
            let need = [17, 0, 23, 17, 77];
            let slots = window_slots(&sizes, &need, budget, 2);
            let mut counts = [0; 5];
            for (i, owner) in slots.iter().enumerate() {
                if let Some(layer) = *owner {
                    assert_eq!(need[layer], sizes[i]);
                    counts[layer] += 1;
                }
            }
            assert_eq!(counts.iter().sum::<usize>(), budget.min(6));
            assert!(counts.iter().all(|&n| n <= 2));
            assert_eq!(counts[1] + counts[4], 0);
            assert_eq!(slots[0], None);
        }
    }

    #[test]
    fn reclaimed_fragments_preserve_complete_slots_and_live_bytes() {
        for widths in [&[8, 8, 12, 16, 16][..], &[10], &[3, 42, 9], &[4096, 8192]] {
            let pattern = slot_pattern(widths);
            for keep in 0..=129 {
                let full = mixed_offsets(128, keep, &pattern).collect::<Vec<_>>();
                let packed = packed_offsets(128, keep, &pattern).collect::<Vec<_>>();
                assert!(packed.starts_with(&full));
                let mut end = 128;
                for (offset, len) in packed {
                    assert_eq!(offset + len, end);
                    assert!(offset >= keep && widths.contains(&len));
                    end = offset;
                }
                assert!(end.saturating_sub(keep) < *widths.iter().min().unwrap());
            }
        }
        assert_eq!(
            packed_offsets(100, 60, &[48, 24, 16]).collect::<Vec<_>>(),
            [(76, 24), (60, 16)]
        );
        assert!(packed_offsets(100, 0, &[]).next().is_none());
    }
}
