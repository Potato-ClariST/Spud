use super::*;

#[test]
fn compact_restore_handles_cycles_and_disjoint_rounds() {
    let identity: Vec<spud_format::ExpertId> = (0..=255).collect();
    for first in [0, 1, 7, 63, 128, 217, 255, 256] {
        let mut slots = identity.clone();
        for seed in 1..=96 {
            let scores: Vec<_> = (0..256).map(|id| (id * seed + 3) % 29).collect();
            placement_delta(&mut slots, &scores, first);
            let mut contents = identity.clone();
            for (id, &slot) in slots.iter().enumerate() {
                contents[slot as usize] = id as spud_format::ExpertId;
            }
            for batch in restore_rounds(&slots) {
                let mut used = [false; 256];
                for (a, b) in batch {
                    assert!(a < b && !used[a] && !used[b]);
                    used[a] = true;
                    used[b] = true;
                    contents.swap(a, b);
                }
            }
            assert_eq!(contents, identity);
        }
    }
}

#[test]
fn replace_only_idle_slots_with_clear_demand() {
    let mut map: Vec<spud_format::ExpertId> = (0..=255).collect();
    map.swap(0, 255);
    let mut heat = [4; 256];
    assert!(idle_delta(&mut map, &heat, 2).is_empty());
    heat[255] = 0;
    heat[1] = 2;
    heat[4] = 10;
    heat[5] = 9;
    assert_eq!(idle_delta(&mut map, &heat, 2), vec![(0, 4)]);
    assert_eq!((map[4], map[255], map[0]), (0, 4, 255));
    assert!(idle_delta(&mut map, &heat, 2).is_empty());
    assert!(idle_delta(&mut map, &[0; 256], 2).is_empty());
}

#[test]
fn retarget_moves_only_crossings_and_reverses_cycles() {
    for first in [0, 1, 7, 63, 128, 255, 256] {
        let mut slots: Vec<spud_format::ExpertId> = (0..=255).collect();
        let mut contents = slots.clone();
        let mut history = Vec::new();
        for seed in [2, 11, 19, 1, 7] {
            let scores: Vec<_> = (0..256).map(|id| (id * seed + 3) % 29).collect();
            let mut desired: Vec<spud_format::ExpertId> = (0..=255).collect();
            for (a, b) in promotions(&scores, first) {
                desired.swap(a, b);
            }
            let changes = slots
                .iter()
                .zip(&desired)
                .filter(|&(&now, &want)| (now as usize) >= first && (want as usize) < first)
                .count();
            let swaps = placement_delta(&mut slots, &scores, first);
            assert_eq!(swaps.len(), changes);
            for &(a, b) in &swaps {
                assert!(a < first && b >= first);
                contents.swap(a, b);
            }
            for (id, &slot) in slots.iter().enumerate() {
                assert_eq!(contents[slot as usize] as usize, id);
                assert_eq!((slot as usize) < first, (desired[id] as usize) < first);
            }
            assert!(placement_delta(&mut slots, &scores, first).is_empty());
            history.push(swaps);
        }
        for batch in history.into_iter().rev() {
            for (a, b) in batch {
                contents.swap(a, b);
            }
        }
        assert!(contents.into_iter().eq(0..=255));
    }
}

#[test]
fn wide_logical_ids_cross_the_8_bit_boundary() {
    let mut slots: Vec<spud_format::ExpertId> = (0..512).collect();
    let mut hits = vec![0; 512];
    hits[511] = 1000;
    let pairs = placement_delta(&mut slots, &hits, 200);
    assert_eq!(pairs, [(0, 511)]);
    assert_eq!(slots[511], 0);
    assert_eq!(slots[0], 511);
    assert!(idle_delta(&mut slots, &hits, 200).is_empty());
    let mut identity = slots.clone();
    for round in restore_rounds(&slots) {
        for (a, b) in round {
            identity.swap(a, b);
        }
    }
    assert!(
        identity
            .iter()
            .enumerate()
            .all(|(i, &id)| usize::from(id) == i)
    );
}
