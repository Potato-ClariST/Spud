use super::*;
#[derive(Clone)]
pub(in crate::resident) struct Heat {
    width: usize,
    selected: usize,
    pub(super) previous: Vec<u32>,
    #[cfg(feature = "matrix-trial")]
    pub(in crate::resident) committed: Option<Vec<Vec<u32>>>,
    pub(super) scores: Vec<f64>,
    pub(super) rows: f64,
}

// A workspace-local aggregate of committed decode routes. No token IDs or
// per-turn routing tables survive. Workspace changes discard this prior.
#[derive(Default)]
pub(in crate::resident) struct DecodePrior(Vec<f64>);

impl DecodePrior {
    pub fn observe(&mut self, prompt: &Heat, decoded: &Heat) {
        let base = prompt.rows.min(DECODE_HISTORY as f64);
        let rows = decoded.rows - base;
        if rows < 64. {
            return;
        }
        let scale = base / prompt.rows.max(1.);
        let retain = if self.0.is_empty() { 0. } else { 0.75 };
        self.0.resize(prompt.scores.len(), 0.);
        for ((dst, &after), &before) in self.0.iter_mut().zip(&decoded.scores).zip(&prompt.scores) {
            let hits = (after - before * scale).max(0.);
            *dst = retain * *dst + (1. - retain) * hits / rows;
        }
    }

    pub fn seed(&self, heat: &mut Heat) -> bool {
        if self.0.is_empty() || self.0.len() != heat.scores.len() {
            return false;
        }
        heat.rows = 192.;
        for (dst, &rate) in heat.scores.iter_mut().zip(&self.0) {
            *dst = rate * heat.rows;
        }
        true
    }
}

impl Heat {
    #[cfg(feature = "matrix-trial")]
    pub fn tracing() -> bool {
        std::env::var_os("SPUD_BENCH_ROUTE_COUNTS").is_some()
    }
    #[cfg(feature = "matrix-trial")]
    pub fn trace_counts(&mut self) {
        if Self::tracing() && self.committed.is_none() {
            self.committed = Some(vec![vec![0; self.width]; self.scores.len() / self.width]);
        }
    }

    // Same update and scale as observe followed by scores, for the first tile.
    pub fn project_layer(&self, layer: usize, counts: &[u32], n: usize) -> [u32; EXPERTS] {
        let decay = (-(n as f64) / 4096.).exp2();
        std::array::from_fn(|j| {
            let score = self.scores[layer * EXPERTS + j] * decay + f64::from(counts[j]);
            (score * 256.).round() as u32
        })
    }

    #[cfg(test)]
    pub fn new() -> Self {
        Self::allocate(N, EXPERTS, 8)
    }

    pub fn for_model(spec: &spud_format::ModelSpec) -> Self {
        Self::allocate(spec.expert_count(), spec.num_experts(), spec.top_k())
    }
    fn allocate(count: usize, width: usize, selected: usize) -> Self {
        Self {
            width,
            selected,
            previous: vec![0; count],
            #[cfg(feature = "matrix-trial")]
            committed: None,
            scores: vec![0.; count],
            rows: 0.,
        }
    }

    // A prior can carry at most 32 prompt rows of evidence per layer.
    // Fresh routes keep their ordinary weight, including after a retry.
    pub fn seed(&mut self, counts: &[u32]) -> bool {
        assert_eq!(counts.len(), self.scores.len());
        if counts.iter().all(|&n| n == 0) {
            return false;
        }
        self.rows = 32.;
        for (dst, src) in self
            .scores
            .chunks_exact_mut(self.width)
            .zip(counts.chunks_exact(self.width))
        {
            let total = src.iter().map(|&n| f64::from(n)).sum::<f64>().max(1.);
            for (score, &count) in dst.iter_mut().zip(src) {
                *score = f64::from(count) * (32. * self.selected as f64) / total;
            }
        }
        true
    }

    // Count only newly routed rows. Decay the history once per prompt
    // tile, with a half life of 4096 input tokens independent of tile size.
    pub fn observe(&mut self, totals: &[Vec<u32>], n: usize) {
        let decay = (-(n as f64) / 4096.).exp2();
        self.rows = self.rows * decay + n as f64;
        for (i, &total) in totals.iter().flatten().enumerate() {
            self.scores[i] = self.scores[i] * decay + f64::from(total - self.previous[i]);
            self.previous[i] = total;
        }
    }

    pub fn scores(&self) -> Vec<Vec<u32>> {
        if self.width == 0 {
            return vec![];
        }
        self.scores
            .chunks_exact(self.width)
            .map(|layer| layer.iter().map(|x| (x * 256.).round() as u32).collect())
            .collect()
    }

    pub fn restart_counts(&mut self) {
        self.previous.fill(0);
    }

    // Radiance core/place/heat.h caps prefill credit so recent decode
    // routes can change placement. Preserve the relative prompt ranking.
    pub fn cap(&mut self) {
        self.cap_rows(DECODE_HISTORY);
    }

    pub fn cap_for_decode(&mut self, prompt: usize, rolling: bool) {
        // Preserve prompt ranking for the initial loan. During generation,
        // a long tool list should count for at most one early probe window.
        if rolling && prompt >= LONG_PROMPT {
            self.cap_rows(DECODE_PROBE as u64);
        } else {
            self.cap();
        }
    }

    pub(super) fn cap_rows(&mut self, rows: u64) {
        let cap = rows as f64;
        if self.rows > cap {
            for x in &mut self.scores {
                *x *= cap / self.rows;
            }
            self.rows = cap;
        }
    }

    // Charge each distinct stripe once per wave, including rejected rows.
    // Only the private replica ranking receives this signal. Committed
    // history, routing, generation and rollback are independent.
    #[cfg(feature = "matrix-trial")]
    pub(in crate::resident) fn grouped(&mut self, rows: &[[u8; 12]], width: usize) {
        debug_assert_eq!((self.width, self.selected), (EXPERTS, 8));
        self.rows += width as f64;
        for (layer, group) in self
            .scores
            .as_chunks_mut::<EXPERTS>()
            .0
            .iter_mut()
            .zip(rows.chunks_exact(width))
        {
            let mut seen = [0u64; EXPERTS / 64];
            for row in group {
                for &id in &row[4..] {
                    let i = id as usize;
                    let bit = 1u64 << (i % 64);
                    if seen[i / 64] & bit == 0 {
                        layer[i] += 1.;
                        seen[i / 64] |= bit;
                    }
                }
            }
        }
    }

    pub fn decode(&mut self, rows: &[[u8; 12]], width: usize, keep: usize) {
        // The HIP route packet belongs to the compact Qwen4 adapter.
        debug_assert_eq!((self.width, self.selected), (EXPERTS, 8));
        self.rows += keep as f64;
        // Grouped verification demand may include rejected draft rows. This
        // counter only sees the accepted prefix of the target route packet.
        #[cfg(feature = "matrix-trial")]
        if let Some(committed) = &mut self.committed {
            for (totals, group) in committed.iter_mut().zip(rows.chunks_exact(width)) {
                for row in &group[..keep] {
                    for &id in &row[4..] {
                        totals[id as usize] += 1;
                    }
                }
            }
        }
        for (layer, row) in self
            .scores
            .as_chunks_mut::<EXPERTS>()
            .0
            .iter_mut()
            .zip(rows.chunks_exact(width))
        {
            for step in &row[..keep] {
                for &id in &step[4..] {
                    layer[id as usize] += 1.;
                }
            }
        }
    }
}

#[cfg(all(test, feature = "matrix-trial"))]
#[test]
fn grouped_demand_has_one_vote_per_expert_and_does_not_mutate_commits() {
    let mut routes = [[0u8; 12]; LAYERS * 3];
    for group in routes.as_chunks_mut::<3>().0 {
        for (i, row) in group.iter_mut().enumerate() {
            row[4..].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8 + i as u8]);
        }
    }
    let mut committed = Heat::new();
    committed.committed = Some(vec![vec![0; EXPERTS]; LAYERS]);
    let mut demand = committed.clone();
    committed.decode(&routes, 3, 1);
    let saved = committed.scores();
    demand.grouped(&routes, 3);
    assert_eq!(committed.scores(), saved);
    for row in committed.committed.unwrap() {
        assert_eq!(row.iter().sum::<u32>(), 8);
        assert_eq!(&row[8..11], &[1, 0, 0]);
    }
    assert!(
        demand
            .committed
            .as_ref()
            .unwrap()
            .iter()
            .flatten()
            .all(|&v| v == 0)
    );
    for (plain, charged) in saved.iter().zip(demand.scores()) {
        assert_eq!(&plain[8..11], &[256, 0, 0]);
        assert_eq!(&charged[1..11], &[256; 10]);
    }
}
