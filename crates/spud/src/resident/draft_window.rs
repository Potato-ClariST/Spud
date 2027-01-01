//! Per-request verification planning for a causal drafter with variable block cost.
//! N includes the anchor. No target model, token IDs or GPU APIs are needed.

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Schedule<const N: usize> {
    // Leading zeros are padding. The optimal path can be reconstructed
    // directly from the last segment, with no allocation during generation.
    widths: [usize; N],
}

impl<const N: usize> Schedule<N> {
    pub fn fixed(width: usize) -> Self {
        assert!(width > 0 && width <= N);
        Self { widths: [width; N] }
    }

    pub fn passes(&self, rows: usize) -> impl Iterator<Item = usize> + '_ {
        let mut remaining = rows.min(N);
        self.widths
            .iter()
            .skip_while(|&&n| n == 0)
            .scan((), move |_, &width| {
                let take = remaining.min(width);
                remaining -= take;
                (take > 0).then_some(take)
            })
    }
}

pub(super) struct Window<const N: usize> {
    width: usize,
    // Conditional probability that a reached position matches the target.
    hit: [f64; N],
    // Observed seconds per pass indexed by number of input rows minus one.
    cost: [f64; N],
    // Draft latency is paid once per planned prefix, even on early rejection.
    // Separate the two head modes while sharing the target pass estimates.
    draft: f64,
    prices: [[f64; N]; 2],
    head: usize,
    samples: usize,
    current: Schedule<N>,
}

fn update(mean: &mut f64, value: f64) {
    if value.is_finite() && value > 0.0 {
        if *mean == 0.0 {
            *mean = value;
        } else {
            *mean += (value - *mean) / 8.0;
        }
    }
}

impl<const N: usize> Window<N> {
    pub fn new(width: usize) -> Self {
        Self {
            width,
            hit: [0.5; N],
            cost: [0.0; N],
            draft: 0.0,
            prices: [[0.0; N]; 2],
            head: 0,
            samples: 0,
            current: Schedule::fixed(width),
        }
    }

    pub fn pass(&mut self, rows: usize, seconds: f64) {
        assert!((1..=self.width).contains(&rows));
        update(&mut self.cost[rows - 1], seconds);
    }

    // The last prediction is useful for learning even when it cannot be
    // used as an input. An N-row prefix cannot request an N+1st row.
    fn price(&self, prefix: usize) -> f64 {
        let index = prefix.min(N - 1);
        let costs = &self.prices[self.head];
        if costs[index] > 0.0 {
            return costs[index];
        }
        // Avoid probes purely for pricing. Interpolate between measured
        // lengths and use the closest sample outside that range.
        let lower = (0..index).rev().find(|&i| costs[i] > 0.0);
        let upper = (index + 1..N).find(|&i| costs[i] > 0.0);
        match (lower, upper) {
            (Some(a), Some(b)) => {
                costs[a] + (costs[b] - costs[a]) * (index - a) as f64 / (b - a) as f64
            }
            (Some(i), None) | (None, Some(i)) => costs[i],
            _ => self.draft,
        }
    }

    pub fn observe(&mut self, accepted: usize, compared: usize, draft_s: f64, draft_rows: usize) {
        assert!(accepted <= compared && compared < N);
        if compared == 0 {
            return;
        }
        assert!((2..=N).contains(&draft_rows));
        update(&mut self.draft, draft_s);
        update(&mut self.prices[self.head][draft_rows - 1], draft_s);
        self.samples += 1;
        // A mismatch censors the suffix. A voluntary stop censors it too.
        for p in &mut self.hit[..accepted] {
            *p += (1.0 - *p) / 8.0;
        }
        if accepted < compared {
            self.hit[accepted] *= 7.0 / 8.0;
        }
    }

    pub fn schedule(&mut self, compact: bool) -> Schedule<N> {
        self.head = usize::from(compact);
        // Sample each supported multi-row width once. Periodic full blocks
        // let a shortened policy discover a change in the request's text.
        if self.samples < self.width.saturating_sub(1) {
            let mut probe = Schedule::fixed(self.width);
            probe.widths[0] = self.width - self.samples;
            return probe;
        }
        if self.samples < 8 || self.samples.is_multiple_of(16) {
            return Schedule::fixed(self.width);
        }
        if self.samples.is_multiple_of(4) && self.draft > 0.0 {
            self.reconsider();
        }
        self.current
    }

    fn reconsider(&mut self) {
        let mut reach = [1.0; N];
        for i in 1..N {
            reach[i] = reach[i - 1] * self.hit[i - 1];
        }
        // The probability of paying for a segment depends only on its start.
        // Find the cheapest partition for every possible prefix in O(N*width).
        let mut costs = [f64::INFINITY; N];
        let mut parent = [0; N];
        let mut best = 0.0;
        let mut rates = [0.0; N];
        let mut delivered = 0.0;
        for i in 1..=N {
            delivered += reach[i - 1];
            for rows in 1..=self.width.min(i) {
                let rate = self.cost[rows - 1];
                if rate == 0.0 {
                    continue;
                }
                let start = i - rows;
                let prior = if start == 0 { 0.0 } else { costs[start - 1] };
                let price = prior + rate * reach[start];
                if price < costs[i - 1] {
                    costs[i - 1] = price;
                    parent[i - 1] = rows;
                }
            }
            // The DP stores only target costs. Charging a draft at the
            // first segment would price longer plans as short proposals.
            let gain = delivered / (costs[i - 1] + self.price(i));
            rates[i - 1] = gain;
            if gain > best {
                best = gain;
            }
        }
        // Prices are noisy. Inside the existing switching margin prefer
        // delivering more tokens per round. Compare with the global optimum
        // to prevent a chain of progressively slower extensions.
        const MARGIN: f64 = 1.04;
        if best == 0.0 {
            return;
        }
        let mut end = rates.iter().position(|&rate| rate == best).unwrap() + 1;
        // Avoid paying for an almost unreachable suffix. An extension must
        // increase expected delivery relative to the last useful prefix.
        let mut tokens: f64 = reach[..end].iter().sum();
        let mut extended = tokens;
        let first_extension = end;
        for i in first_extension..N {
            extended += reach[i];
            if rates[i] * MARGIN >= best && extended > MARGIN * tokens {
                end = i + 1;
                tokens = extended;
            }
        }
        let mut previous = 0.0;
        let mut start = 0;
        for rows in self.current.passes(N) {
            let price = self.cost[rows - 1];
            if price == 0.0 {
                previous = f64::INFINITY;
                break;
            }
            previous += reach[start] * price;
            start += rows;
        }
        previous += self.price(start);
        let current_tokens: f64 = reach[..start].iter().sum();
        let current_rate = current_tokens / previous;
        if best <= MARGIN * current_rate {
            // A near tie alone is insufficient to disturb an existing plan.
            let next_tokens: f64 = reach[..end].iter().sum();
            if next_tokens <= MARGIN * current_tokens {
                return;
            }
        }
        self.current.widths.fill(0);
        for slot in self.current.widths.iter_mut().rev() {
            if end == 0 {
                break;
            }
            *slot = parent[end - 1];
            end -= *slot;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn censor_unseen_positions_and_probe_again() {
        let mut w = Window::<8>::new(3);
        w.pass(3, 0.03);
        w.pass(2, 0.01);
        for _ in 0..12 {
            w.observe(1, 2, 0.001, 8);
        }
        assert_eq!(w.hit[2], 0.5);
        let plan = w.schedule(false);
        assert_eq!(plan.passes(8).next(), Some(2));
        assert!(plan.passes(8).sum::<usize>() < 8);
        for _ in 0..4 {
            w.observe(1, 1, 0.001, 2);
        }
        assert_eq!(w.schedule(false).passes(8).collect::<Vec<_>>(), [3, 3, 2]);
        assert_eq!(w.hit[2], 0.5);
    }

    #[test]
    fn prefix_prices_follow_executed_rows_and_head_mode() {
        let mut w = Window::<8>::new(4);
        w.observe(0, 1, 2.0, 3);
        w.observe(0, 1, 7.0, 8);
        assert_eq!(w.price(1), 2.0);
        assert_eq!(w.price(4), 4.0);
        assert_eq!(w.price(7), w.price(8));
        w.schedule(true);
        w.observe(1, 1, 1.0, 3);
        w.observe(0, 1, f64::NAN, 3);
        assert_eq!(w.price(4), 1.0);
        w.schedule(false);
        assert_eq!(w.price(4), 4.0);
    }

    #[test]
    fn wider_blocks_and_budgets() {
        let mut w = Window::<16>::new(4);
        for i in 1..=4 {
            w.pass(i, 0.01);
        }
        for _ in 0..60 {
            w.observe(15, 15, 0.025, 16);
        }
        assert_eq!(
            w.schedule(false).passes(16).collect::<Vec<_>>(),
            [4, 4, 4, 4]
        );
        for n in 0..=16 {
            let plan = w.schedule(false);
            assert!(plan.passes(n).all(|i| (1..=4).contains(&i)));
            assert_eq!(plan.passes(n).sum::<usize>(), n);
        }
    }

    #[test]
    fn full_draft_price_can_justify_more_passes() {
        let mut w = Window::<6>::new(2);
        w.pass(2, 1.0);
        w.samples = 12;
        w.hit = [0.95, 0.9, 0.1, 0.9, 0.1, 0.9];
        w.draft = 0.01;
        assert_eq!(w.schedule(false).passes(6).sum::<usize>(), 2);
        w.draft = 10.0;
        assert_eq!(w.schedule(false).passes(6).sum::<usize>(), 6);
    }

    #[test]
    fn extend_a_short_plan_only_inside_the_rate_margin() {
        // At p=0.9, two more rows deliver 81% more tokens per round.
        // The longer plan is just below the peak rate in the first case.
        for (long_cost, expected) in [(0.15, 4), (0.25, 2)] {
            let mut w = Window::<4>::new(2);
            w.cost[1] = 1.0;
            w.hit.fill(0.9);
            w.prices[0][2] = 0.05;
            w.prices[0][3] = long_cost;
            w.current = Schedule {
                widths: [0, 0, 0, 2],
            };
            w.reconsider();
            assert_eq!(w.current.passes(4).sum::<usize>(), expected);
        }
    }

    #[test]
    fn planner_matches_exhaustive_prefix_and_partition_search() {
        // Every bit marks the end of a pass. A nonzero mask identifies one
        // partition of one prefix. Check the retention margin independently.
        for width in 1..=6 {
            for misses in 0..32 {
                let mut w = Window::<6>::new(width);
                w.samples = 12;
                w.draft = 0.7;
                w.prices[0] = [0., 0.35, 0.5, 0.55, 0.65, 0.8];
                w.cost = [1.0, 1.35, 1.61, 2.9, 3.0, 3.2];
                for (i, p) in w.hit.iter_mut().enumerate() {
                    *p = if misses & (1 << i) == 0 { 0.94 } else { 0.18 };
                }
                let chosen = w.schedule(false);
                let score = |passes: &[usize]| {
                    let mut time = w.prices[0][passes.iter().sum::<usize>().min(5)];
                    let mut tokens = 0.0;
                    let mut survival = 1.0;
                    let mut pos = 0;
                    for &rows in passes {
                        time += survival * w.cost[rows - 1];
                        for _ in 0..rows {
                            tokens += survival;
                            survival *= w.hit[pos];
                            pos += 1;
                        }
                    }
                    tokens / time
                };
                let actual = score(&chosen.passes(6).collect::<Vec<_>>());
                for mask in 1..64 {
                    let mut start = 0;
                    let mut candidate = vec![];
                    for i in 0..6 {
                        if mask & (1 << i) != 0 {
                            candidate.push(i + 1 - start);
                            start = i + 1;
                        }
                    }
                    if candidate.iter().all(|&n| n <= width) {
                        assert!(
                            score(&candidate) <= actual * 1.04 + 1e-12,
                            "width={width} hits={:?} chosen={chosen:?} gain={actual} alternative={candidate:?} gain={}",
                            w.hit,
                            score(&candidate)
                        );
                    }
                }
            }
        }
    }
}
