// SPDX-License-Identifier: Apache-2.0
// Adapted portions Copyright 2026 Deadcode and the radiance contributors.
// Modified by the Spud contributors for Rust host sampling and candidate selection. See THIRD_PARTY.md.
//! Rust subset of Radiance core/sample/host_ref.cpp and abi/rad_sample.h,
//! derived from llama.cpp. See THIRD_PARTY.md. Keep the host chain's order,
//! precisions, candidate cap and per-output-position RNG.
use anyhow::{Result, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
pub(super) struct Sampling {
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    #[serde(default = "random_seed", deserialize_with = "optional_seed")]
    seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: random_seed(),
        }
    }
}

fn random_seed() -> Option<u64> {
    getrandom::u64().ok()
}

fn optional_seed<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    Ok(Option::<u64>::deserialize(d)?.or_else(random_seed))
}

fn uniform(seed: u64, position: usize) -> f64 {
    const STEP: u64 = 0x9e3779b97f4a7c15;
    let mut z = seed
        .wrapping_mul(STEP)
        .wrapping_add(position as u64)
        .wrapping_add(STEP);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((z ^ (z >> 31)) >> 40) as f64 / 16777216.
}

#[test]
fn short_top20_ignores_only_empty_ranks() {
    let empty = f32::from_bits(u32::MAX);
    assert_eq!(
        unpack_top20(&[-5., 0., f32::NEG_INFINITY, empty]),
        vec![(-5., 0)]
    );
}
fn unpack_top20(row: &[f32]) -> Vec<(f32, u32)> {
    row.as_chunks::<2>()
        .0
        .iter()
        .filter(|p| p[0] != f32::NEG_INFINITY || p[1].to_bits() != u32::MAX)
        .map(|p| (p[0], p[1].to_bits()))
        .collect()
}

// Empirically measured crossover on RX 9070 XT (Phase F bilingual chat AB/BA,
// 3 pairs per point): GPU sampling beats host through top_k = 256 (-0.212 s),
// regresses at top_k = 512 (+0.606 s) and omitted top_k / k = 1024 (+2.173 s),
// and regresses with non-zero penalties even at top_k = 20 (+0.948 s).
pub(super) const GPU_SAMPLING_MAX_TOP_K: usize = 256;

impl Sampling {
    pub fn top20_temperature(&self) -> Option<f32> {
        self.temperature.filter(|&temp| {
            temp > 0.
                && self.top_k == Some(20)
                && self.frequency_penalty.unwrap_or(0.) == 0.
                && self.presence_penalty.unwrap_or(0.) == 0.
        })
    }

    pub fn pick_top20(&self, row: &[f32], position: usize) -> u32 {
        self.draw(unpack_top20(row), position)
    }

    pub fn penalties(&self) -> (f32, f32) {
        (
            self.frequency_penalty.unwrap_or(0.),
            self.presence_penalty.unwrap_or(0.),
        )
    }

    /// DFlash and direct lookup have no penalty history for rejected rows.
    pub fn can_verify(&self, gpu_sampling: bool) -> bool {
        self.plain_greedy() || (gpu_sampling && self.device_sampling_eligible())
    }
    pub fn device_sampling_eligible(&self) -> bool {
        !self.plain_greedy()
            && self.penalties() == (0., 0.)
            && self.device_draw(0).top <= GPU_SAMPLING_MAX_TOP_K
    }
    pub fn device_draw(&self, position: usize) -> crate::draw::Draw {
        use crate::draw::{Draw, GREEDY};
        let temp = self.temperature.unwrap_or(0.);
        if temp == 0. || self.top_k == Some(1) {
            return GREEDY;
        }
        Draw {
            temp,
            top: self.top_k.filter(|&k| k != 0).unwrap_or(1024),
            mass: self.top_p.unwrap_or(1.),
            minimum: self.min_p.unwrap_or(0.),
            uniform: uniform(self.seed.unwrap_or_default(), position) as f32,
        }
    }
    pub fn plain_greedy(&self) -> bool {
        (self.temperature.unwrap_or(0.) == 0. || self.top_k == Some(1))
            && self.frequency_penalty.unwrap_or(0.) == 0.
            && self.presence_penalty.unwrap_or(0.) == 0.
    }

    pub fn validate(&self) -> Result<()> {
        let temp = self.temperature.unwrap_or(0.);
        ensure!(
            temp == 0. || (1e-6..=2.).contains(&temp),
            "invalid temperature"
        );
        ensure!(temp == 0. || self.seed.is_some(), "random seed unavailable");
        ensure!(self.top_k.unwrap_or(0) <= 1024, "top_k exceeds 1024");
        for p in [self.top_p, self.min_p].into_iter().flatten() {
            ensure!((0.0..=1.).contains(&p), "invalid sampling probability");
        }
        for p in [self.frequency_penalty, self.presence_penalty]
            .into_iter()
            .flatten()
        {
            ensure!((-2.0..=2.).contains(&p), "invalid penalty");
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn pick(&self, mut logits: Vec<f32>, generated: &[u32]) -> u32 {
        self.pick_row(&mut logits, generated, &[])
    }

    // The accepted prefix is part of the output history even before the
    // worker publishes this block. Rejected rows consume no random draws.
    pub fn pick_row(&self, logits: &mut [f32], generated: &[u32], accepted: &[u32]) -> u32 {
        // The runtime checks the whole row for finite values before sampling.
        self.penalize(logits, generated, accepted);
        let temp = self.temperature.unwrap_or(0.);
        let k = self.top_k.filter(|&k| k != 0).unwrap_or(1024);
        if temp == 0. || k == 1 {
            return crate::best(logits);
        }
        self.draw(
            best_scaled(logits, temp, k),
            generated.len() + accepted.len(),
        )
    }

    fn penalize(&self, logits: &mut [f32], generated: &[u32], accepted: &[u32]) {
        let freq = self.frequency_penalty.unwrap_or(0.);
        let pres = self.presence_penalty.unwrap_or(0.);
        if freq != 0. || pres != 0. {
            let mut counts = std::collections::HashMap::new();
            for &id in generated.iter().chain(accepted) {
                *counts.entry(id).or_insert(0usize) += 1;
            }
            for (id, n) in counts {
                logits[id as usize] -= n as f32 * freq + pres;
            }
        }
    }
    fn truncate(&self, ids: &mut Vec<(f32, u32)>) {
        let max = ids[0].0;
        let p = self.top_p.unwrap_or(1.);
        if p < 1. {
            let weights = ids.iter().map(|&(x, _)| f64::from((x - max).exp()));
            let sum: f64 = weights.clone().sum();
            let mut mass = 0f32;
            if let Some(i) = weights.into_iter().position(|w| {
                mass += (w / sum) as f32;
                mass >= p
            }) {
                ids.truncate(i + 1);
            }
        }
        if let Some(p) = self.min_p.filter(|&p| p > 0.) {
            let threshold = max + p.ln();
            ids.retain(|&(x, _)| x >= threshold);
        }
    }
    fn draw(&self, mut ids: Vec<(f32, u32)>, position: usize) -> u32 {
        self.truncate(&mut ids);
        let max = ids[0].0;
        let weight = |&(x, _): &(f32, u32)| (f64::from(x) - f64::from(max)).exp();
        let sum: f64 = ids.iter().map(weight).sum();
        let target = uniform(self.seed.unwrap_or_default(), position) * sum;
        let mut acc = 0.;
        for candidate in &ids {
            acc += weight(candidate);
            if acc >= target {
                return candidate.1;
            }
        }
        ids.last().unwrap().1
    }
}

// The k best logits after division by the temperature, in the order of a
// full sort: scaled value descending, then ID ascending. Division by a
// positive temperature never reverses an order, so a later logit at or below
// the k-th candidate's raw logit scales to at most its value, and loses any
// tie on its larger ID. Ties that rounding creates among kept candidates are
// broken by the same comparison as the full sort.
fn best_scaled(logits: &[f32], temp: f32, k: usize) -> Vec<(f32, u32)> {
    let order = |a: &(f32, u32), b: &(f32, u32)| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1));
    let k = k.min(logits.len());
    let mut kept = Vec::with_capacity(2 * k);
    let mut floor = f32::NEG_INFINITY;
    // Most late blocks cannot change the top-k. Test a whole block with
    // vector comparisons before entering the ordered scalar path.
    const BLOCK: usize = 64;
    for (block, row) in logits.chunks(BLOCK).enumerate() {
        if let Ok(values) = <&[f32; BLOCK]>::try_from(row)
            && !values.iter().fold(false, |any, &x| any | (x > floor))
        {
            continue;
        }
        for (offset, &x) in row.iter().enumerate() {
            if x <= floor {
                continue;
            }
            kept.push((x / temp, (block * BLOCK + offset) as u32));
            if kept.len() == 2 * k {
                kept.select_nth_unstable_by(k - 1, order);
                kept.truncate(k);
                floor = logits[kept[k - 1].1 as usize];
            }
        }
    }
    if kept.len() > k {
        kept.select_nth_unstable_by(k - 1, order);
        kept.truncate(k);
    }
    kept.sort_unstable_by(order);
    kept
}

#[cfg(test)]
mod tests;

mod rejection;
#[cfg(feature = "hip")]
pub(super) use rejection::Distribution;
