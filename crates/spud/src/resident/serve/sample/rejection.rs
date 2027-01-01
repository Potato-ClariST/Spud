//! Exact speculative acceptance and positive residual sampling. Filtering
//! shares the existing host sampler (Radiance, Apache-2.0, see THIRD_PARTY).
use super::*;

pub(in crate::resident::serve) struct Distribution(Vec<(u32, f64)>);

impl Sampling {
    pub(in crate::resident::serve) fn distribution(
        &self,
        row: &mut [f32],
        history: &[u32],
        prefix: &[u32],
    ) -> Result<Distribution> {
        ensure!(row.iter().all(|x| x.is_finite()), "nonfinite logits");
        self.penalize(row, history, prefix);
        let temp = self.temperature.unwrap_or_default();
        let k = self.top_k.filter(|&k| k != 0).unwrap_or(1024);
        if temp == 0. || k == 1 {
            return Ok(Distribution::point(crate::best(row)));
        }
        let mut ids = best_scaled(row, temp, k);
        self.truncate(&mut ids);
        let max = ids[0].0 as f64;
        let mut weights: Vec<_> = ids
            .into_iter()
            .map(|(v, id)| (id, (v as f64 - max).exp()))
            .collect();
        let sum: f64 = weights.iter().map(|w| w.1).sum();
        ensure!(sum.is_finite() && sum > 0., "invalid distribution");
        for w in &mut weights {
            w.1 /= sum;
        }
        weights.sort_unstable_by_key(|x| x.0);
        Ok(Distribution(weights))
    }
    pub(in crate::resident::serve) fn coin(&self, position: usize, stream: usize) -> f64 {
        // Distinct counters for proposal, acceptance, correction and bonus.
        uniform(self.seed.unwrap_or_default(), position * 4 + stream)
    }
}
impl Distribution {
    pub(in crate::resident::serve) fn point(id: u32) -> Self {
        Self(vec![(id, 1.)])
    }
    fn mass(&self, id: u32) -> f64 {
        self.0
            .binary_search_by_key(&id, |v| v.0)
            .map_or(0., |i| self.0[i].1)
    }
    pub(in crate::resident::serve) fn draw(&self, u: f64) -> u32 {
        let mut sum = 0.;
        for &(id, p) in &self.0 {
            sum += p;
            if u < sum {
                return id;
            }
        }
        self.0.iter().rev().find(|v| v.1 > 0.).unwrap().0
    }
    pub(in crate::resident::serve) fn verify(
        mut self,
        q: &Self,
        id: u32,
        coin: f64,
        draw: f64,
    ) -> Result<(bool, u32)> {
        let proposal = q.mass(id);
        ensure!(proposal > 0.);
        if coin * proposal < self.mass(id) {
            return Ok((true, id));
        }
        let mut sum = 0.;
        for (token, p) in &mut self.0 {
            *p = (*p - q.mass(*token)).max(0.);
            sum += *p;
        }
        ensure!(sum > 0., "empty rejection residual");
        Ok((false, self.draw(draw * sum)))
    }
}

#[test]
fn nemochonk_rejection_conserves_probability() -> Result<()> {
    let sampling: Sampling = serde_json::from_str(
        r#"{"temperature":0.9,"top_p":0.96,"top_k":4,"presence_penalty":0.2,"frequency_penalty":-0.3,"seed":41}"#,
    )?;
    let p = sampling.distribution(&mut [1., 2., 1., -3., 1.], &[1, 1], &[0])?;
    let q = sampling.distribution(&mut [2., 1., 0., 2., -4.], &[1, 1], &[0])?;
    // Enumerate the complete conditional distribution, including tokens
    // removed by the top-k or nucleus cutoff in only one of the two rows.
    let mut output = [0.; 5];
    for &(id, weight) in &q.0 {
        let common = p.mass(id).min(weight);
        output[id as usize] += common;
        if common < weight {
            let total: f64 = p.0.iter().map(|&(x, v)| (v - q.mass(x)).max(0.)).sum();
            let mut left = 0.;
            for &(x, v) in &p.0 {
                let width = (v - q.mass(x)).max(0.) / total;
                if width > 0. {
                    let (ok, token) = Distribution(p.0.clone()).verify(
                        &q,
                        id,
                        (1. + common / weight) / 2.,
                        left + width / 2.,
                    )?;
                    assert!(!ok);
                    output[token as usize] += (weight - common) * width;
                    left += width;
                }
            }
        }
    }
    for (id, mass) in output.into_iter().enumerate() {
        assert!((mass - p.mass(id as u32)).abs() < 1e-14);
    }
    let mut counts = [0usize; 5];
    for i in 0..100000 {
        let id = q.draw(sampling.coin(i, 0));
        let (_, got) =
            Distribution(p.0.clone()).verify(&q, id, sampling.coin(i, 1), sampling.coin(i, 2))?;
        counts[got as usize] += 1;
    }
    for (id, c) in counts.into_iter().enumerate() {
        assert!((c as f64 / 100000. - p.mass(id as u32)).abs() < 0.006);
    }
    Ok(())
}
