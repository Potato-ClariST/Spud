use super::*;

// Both prompt schedulers use the same host exponential and FP32 reduction.
pub(in crate::resident) fn normalize(row: &mut [f32; 8]) {
    let max = row[0];
    let mut sum = 0.;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in row {
        *v /= sum;
    }
}

// Stable counting sort on physical slots. Preserve the scalar softmax order
// and promotion counts even after a previous turn has remapped the slots.
pub(in crate::resident) fn compact_routes(
    pairs: &[f32],
    first: usize,
    routes: &mut Vec<u32>,
    weights: &mut [f32],
    mut counts: Option<&mut [u32]>,
    slots: Option<&[spud_format::ExpertId]>,
) -> Result<usize> {
    ensure!(
        pairs.len() == weights.len()
            && pairs.len().is_multiple_of(16)
            && first <= 256
            && routes.is_empty()
    );
    ensure!(
        slots.is_none_or(|m| m.len() == 256) && counts.as_ref().is_none_or(|c| c.len() == 256),
        "compact routing requires 256 experts"
    );
    let mut offsets = [0usize; 257];
    for pair in pairs.as_chunks::<16>().0 {
        for id in &pair[..8] {
            let id = id.to_bits() as usize;
            ensure!(id < 256, "nonfinite router");
            let slot = slots.map_or(id, |map| map[id] as usize);
            ensure!(slot < 256, "physical expert slot exceeds compact ABI");
            offsets[slot + 1] += 1;
        }
    }
    for i in 1..=256 {
        offsets[i] += offsets[i - 1];
    }
    let split = offsets[first];
    routes.resize(offsets[256], 0);
    for (token, (pair, row)) in pairs
        .as_chunks::<16>()
        .0
        .iter()
        .zip(weights.as_chunks_mut::<16>().0)
        .enumerate()
    {
        let (values, inverse) = row.split_at_mut(8);
        values.copy_from_slice(&pair[8..]);
        normalize(values.try_into().unwrap());
        for j in 0..8 {
            let id = pair[j].to_bits() as usize;
            if let Some(freq) = counts.as_deref_mut() {
                freq[id] += 1;
            }
            let slot = slots.map_or(id, |map| map[id] as usize);
            ensure!(slot < 256 && token <= 0x00ff_ffff, "invalid compact route");
            let index = offsets[slot];
            offsets[slot] += 1;
            routes[index] = ((token << 8) | slot) as u32;
            inverse[j] = index as f32;
        }
    }
    Ok(split)
}

// Rank and count logical IDs before mapping them to physical expert slots.
// Sort by slot then router rank. The device owns a contiguous slot prefix.
pub(in crate::resident) fn group_routes(
    scores: &[f32],
    first: usize,
    routes: &mut Vec<u32>,
    weights: &mut [f32],
    counts: Option<&mut [u32]>,
    slots: Option<&[spud_format::ExpertId]>,
) -> Result<usize> {
    ensure!(first <= 256 && routes.is_empty(), "invalid route buffers");
    let pairs = select_routes(scores, weights, counts)?;
    map_routes(pairs, first, routes, weights, slots)
}

pub(super) fn select_routes(
    scores: &[f32],
    weights: &mut [f32],
    mut counts: Option<&mut [u32]>,
) -> Result<Vec<(usize, usize)>> {
    ensure!(scores.iter().all(|s| s.is_finite()), "nonfinite router");
    ensure!(
        scores.len().is_multiple_of(256) && weights.len() * 16 == scores.len(),
        "invalid route buffers"
    );
    ensure!(
        counts.as_ref().is_none_or(|c| c.len() == 256),
        "invalid count width"
    );
    let mut pairs = Vec::with_capacity(scores.len() / 32);
    for (token, (s, row)) in scores
        .as_chunks::<256>()
        .0
        .iter()
        .zip(weights.as_chunks_mut::<16>().0)
        .enumerate()
    {
        let mut ids: [usize; 256] = std::array::from_fn(|i| i);
        let higher = |a: &usize, b: &usize| s[*b].total_cmp(&s[*a]).then(a.cmp(b));
        ids.select_nth_unstable_by(8, higher);
        ids[..8].sort_unstable_by(higher);
        let mut sum = 0.;
        for (j, &id) in ids[..8].iter().enumerate() {
            if let Some(freq) = counts.as_deref_mut() {
                freq[id] += 1;
            }
            row[j] = (s[id] - s[ids[0]]).exp();
            sum += row[j];
            pairs.push((id, token * 8 + j));
        }
        for v in &mut row[..8] {
            *v /= sum;
        }
    }
    Ok(pairs)
}

pub(super) fn map_routes(
    mut pairs: Vec<(usize, usize)>,
    first: usize,
    routes: &mut Vec<u32>,
    weights: &mut [f32],
    slots: Option<&[spud_format::ExpertId]>,
) -> Result<usize> {
    ensure!(
        first <= 256 && slots.is_none_or(|m| m.len() == 256),
        "invalid compact map width"
    );
    for (id, rank) in &mut pairs {
        ensure!(
            *id < 256 && *rank / 8 <= 0x00ff_ffff && *rank / 8 < weights.len() / 16,
            "invalid compact route"
        );
        if let Some(map) = slots {
            *id = usize::from(map[*id]);
        }
        ensure!(*id < 256, "physical expert slot exceeds compact ABI");
    }
    pairs.sort_unstable();
    let device = pairs.partition_point(|&(id, _)| id < first);
    for (slot, (id, rank)) in pairs.into_iter().enumerate() {
        let token = rank / 8;
        weights[token * 16 + 8 + rank % 8] = slot as f32;
        routes.push(((token << 8) | id) as u32);
    }
    Ok(device)
}
