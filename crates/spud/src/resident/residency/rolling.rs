use super::*;
// Return whole slots from the high end, leaving the protected prefix
// and any fragment untouched. All matrix addresses are 16-byte aligned.
#[cfg(test)]
pub(super) fn slots(s: Span, keep: usize) -> impl Iterator<Item = Span> {
    let end = crate::plan::workspace::aligned_end(u64::from(s) as usize, s.size());
    mixed_offsets(end, keep, &[TRIPLE]).map(move |(offset, len)| s.part(offset, len))
}

// Assign a size class before choosing addresses. Rank wins within each
// class, and a small expert may use a larger slot when its class is full.
pub(super) fn fit_classes(
    widths: &[usize],
    slots: impl Iterator<Item = usize>,
    ranked: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let mut free = std::collections::BTreeMap::new();
    for width in slots {
        *free.entry(width).or_insert(0usize) += 1;
    }
    let mut chosen = Vec::new();
    for &(layer, id) in ranked {
        if free.is_empty() {
            break;
        }
        if let Some((&width, count)) = free.range_mut(widths[layer]..).next() {
            chosen.push((layer * EXPERTS + id, width));
            *count -= 1;
            if *count == 0 {
                free.remove(&width);
            }
        }
    }
    chosen
}

// fit_classes can move a small matrix between a tight and an oversized
// slot solely because its rank changed. Reassign the same class tickets
// among equal-size experts. Every original exact match is kept and every
// remaining ticket still fits, with no change to the selected expert set.
pub(super) fn retain_classes(widths: &[usize], chosen: &mut [(usize, usize)], previous: &[usize]) {
    // Only mismatches enter this pool. The ranking and exact matches stay put.
    let mut free =
        std::collections::BTreeMap::<usize, std::collections::BTreeMap<usize, usize>>::new();
    for &(key, class) in chosen.iter() {
        if class != previous[key] {
            *free
                .entry(widths[key / EXPERTS])
                .or_default()
                .entry(class)
                .or_default() += 1;
        }
    }
    for (id, class) in chosen.iter_mut() {
        let key = *id;
        let old = previous[key];
        if old == *class || old == 0 {
            continue;
        }
        let pool = free.get_mut(&widths[key / EXPERTS]).unwrap();
        if let Some(left) = pool.get_mut(&old)
            && *left > 0
        {
            *class = old;
            *left -= 1;
        }
    }
    for (key, class) in chosen {
        if *class == previous[*key] {
            continue;
        }
        let pool = free.get_mut(&widths[*key / EXPERTS]).unwrap();
        // A ticket for every unmatched key remains in its own size class.
        let (&next, left) = pool.iter_mut().find(|(_, n)| **n != 0).unwrap();
        *class = next;
        *left -= 1;
    }
}

pub(super) fn reuse_credit(matrix_bytes: usize, slot_bytes: usize) -> bool {
    matrix_bytes == slot_bytes
}

pub(super) fn rank(
    counts: &[Vec<u32>],
    rt: &Runtime,
    previous: &[bool],
    credit_reuse: bool,
    remaining: usize,
) -> Result<Vec<(usize, usize)>> {
    let mut hot = Vec::with_capacity(N);
    let mut scores = vec![0u64; N];
    for (i, layer) in rt.weights.layers.iter().enumerate() {
        let first = layer.decode.context("device routing required")?.first;
        let total = counts[i].iter().map(|&v| u64::from(v)).sum();
        let policy = if rt.balance.is_some() {
            priority::Policy::Horizon(remaining)
        } else if credit_reuse {
            priority::Policy::Rolling(DECODE_HISTORY)
        } else {
            priority::Policy::Prompt
        };
        for id in 0..EXPERTS {
            let physical = layer.slots.as_ref().map_or(id, |s| s[id] as usize);
            let key = i * EXPERTS + id;
            scores[key] = policy.score(
                counts[i][id],
                total,
                spud_format::families::qwen4::TOP_K,
                previous[key],
            );
            if physical >= first && scores[key] != 0 {
                hot.push((i, id));
            }
        }
    }
    priority::order(&mut hot, |(i, id)| scores[i * EXPERTS + id]);
    Ok(hot)
}
