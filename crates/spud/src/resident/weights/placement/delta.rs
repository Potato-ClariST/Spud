use super::*;
// Choose the same logical VRAM set as a fresh placement, including ties.
// Only a change of tier requires a transfer. Pair each departing expert
// with one arrival and exchange their current physical slots exactly once.
pub(super) fn placement_delta(
    slots: &mut [spud_format::ExpertId],
    counts: &[u32],
    first: usize,
) -> Vec<(usize, usize)> {
    let mut desired = vec![false; slots.len()];
    desired[..first].fill(true);
    for (a, b) in promotions(counts, first) {
        desired[a] = false;
        desired[b] = true;
    }
    let mut departures = Vec::new();
    let mut arrivals = Vec::new();
    for (id, &slot) in slots.iter().enumerate() {
        match ((slot as usize) < first, desired[id]) {
            (true, false) => departures.push(id),
            (false, true) => arrivals.push(id),
            _ => {}
        }
    }
    debug_assert_eq!(departures.len(), arrivals.len());
    departures
        .into_iter()
        .zip(arrivals)
        .map(|(a, b)| {
            let pair = (slots[a] as usize, slots[b] as usize);
            slots.swap(a, b);
            pair
        })
        .collect()
}

// Normalize heat to the equivalent of 128 accepted rows (8 routes per
// row). Keep a resident seen more than once. Charge one upload, one
// eviction and both reverse transfers before allowing a replacement.
pub(super) fn idle_delta(
    slots: &mut [spud_format::ExpertId],
    counts: &[u32],
    first: usize,
) -> Vec<(usize, usize)> {
    let total: u64 = counts.iter().map(|&n| u64::from(n)).sum();
    if total == 0 {
        return vec![];
    }
    let mut ids = vec![0usize; slots.len()];
    for (id, &slot) in slots.iter().enumerate() {
        ids[slot as usize] = id;
    }
    let scores: Vec<_> = ids.iter().map(|&id| counts[id]).collect();
    let routes = 8 * crate::resident::residency::DECODE_HISTORY;
    let mut pairs = promotions(&scores, first);
    pairs.retain(|&(a, b)| {
        u64::from(scores[a]) * routes <= total
            && u64::from(scores[b] - scores[a]) * routes > 4 * total
    });
    for &(a, b) in &pairs {
        slots.swap(ids[a], ids[b]);
    }
    pairs
}

/// Charge both directions of a physical swap against predicted mapped reads.
/// Pair the coldest residents with the hottest non-residents. Logical IDs
/// and all router scores remain untouched. Break ties by logical ID.
#[cfg(feature = "matrix-trial")]
pub(super) fn transfer_delta(
    slots: &mut [spud_format::ExpertId],
    counts: &[u32],
    first: usize,
    remaining: usize,
    selected: usize,
) -> Vec<(usize, usize)> {
    let total: u128 = counts.iter().map(|&v| u128::from(v)).sum();
    let reads = (remaining as u128) * (selected as u128);
    if total == 0 || reads == 0 {
        return vec![];
    }
    let (mut near, mut far): (Vec<_>, Vec<_>) =
        (0..slots.len()).partition(|&i| (slots[i] as usize) < first);
    near.sort_unstable_by_key(|&i| (counts[i], i));
    far.sort_unstable_by_key(|&i| (std::cmp::Reverse(counts[i]), i));
    let mut swaps = Vec::new();
    for (a, b) in near.into_iter().zip(far) {
        let saving = u128::from(counts[b].saturating_sub(counts[a])) * reads;
        if saving <= total * 2 {
            break;
        }
        swaps.push((slots[a] as usize, slots[b] as usize));
        slots.swap(a, b);
    }
    swaps
}

#[test]
#[cfg(feature = "matrix-trial")]
fn transfer_delta_charges_round_trip() {
    let mut slots = [3, 2, 1, 0];
    let heat = [7, 6, 5, 2];
    assert!(transfer_delta(&mut slots, &heat, 2, 4, 2).is_empty());
    assert_eq!(transfer_delta(&mut slots, &heat, 2, 5, 2), vec![(0, 3)]);
    assert_eq!(slots, [0, 2, 1, 3]);
    assert!(transfer_delta(&mut slots, &heat, 2, 5, 2).is_empty());
    assert_eq!(transfer_delta(&mut slots, &heat, 2, 64, 2), vec![(1, 2)]);
    assert_eq!(slots, [0, 1, 2, 3]);
    for first in 0..=4 {
        assert!(transfer_delta(&mut slots, &[0; 4], first, 64, 2).is_empty());
    }
}
