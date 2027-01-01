//! Translate a native mixed-quant expert layout into the shared slot policy.
use super::*;
use crate::plan::slots::verification::{Layer, distribute};

pub(super) fn plan_slots(
    rt: &Runtime,
    sizes: &[usize],
    required: &[usize],
    hot: &[(usize, usize)],
    counts: &[Vec<u32>],
) -> Vec<Option<usize>> {
    // Estimate residual demand after a provisional hot allocation. Use
    // actual eligible experts, excluding permanent pointers and heat-zero IDs.
    let mut residual = [0u64; LAYERS];
    for &(layer, id) in hot.iter().skip(sizes.len() * 3 / 4) {
        residual[layer] += u64::from(counts[layer][id]);
    }
    let layers: Vec<_> = rt
        .weights
        .layers
        .iter()
        .enumerate()
        .map(|(layer, weights)| {
            let mapped = EXPERTS - weights.decode.unwrap().first;
            let total = counts[layer].iter().map(|&x| u64::from(x)).sum::<u64>();
            // Regularize small samples: the smallest positive share is one rank.
            let pressure = (residual[layer] * 65536)
                .checked_div(total)
                .map_or(0, |share| share as u32 + 65536 / 8);
            Layer {
                bytes: required[layer],
                mapped,
                pressure,
            }
        })
        .collect();
    distribute(sizes, &layers, 8)
}
