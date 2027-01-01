//! Settings under test and the rule that picks between them.
use super::*;
use crate::native::optimize::sweep::{TIE, request_seconds};

#[derive(Clone, Copy, Serialize, Debug, PartialEq)]
pub(super) struct Settings {
    pub ctx: u64,
    pub threads: u64,
    pub prefill_chunk: u64,
    pub gpu_experts: u32,
    pub ple_queue_depth: u32,
    pub kv_v: plan::KvValue,
    pub gpu_mib: Option<u64>,
    pub host_headroom_mib: u64,
    /// The planner may give these two up to fit. No case varies them.
    pub prefetch_experts: bool,
    pub map_embedding: bool,
    pub prefill_loan: bool,
    /// Decided by a rule. Every case runs with the same switches.
    #[serde(flatten)]
    pub serving: plan::automatic::Serving,
}

impl Settings {
    /// The first value of each panel row, or the pinned value.
    pub fn base(l: &plan::Limits, panel: &Value) -> Self {
        let first = |key: &str, pinned: u64| panel[key][0].as_u64().unwrap_or(pinned);
        Self {
            ctx: l.ctx,
            threads: first("threads", l.threads.unwrap()),
            prefill_chunk: first("prefill_chunk", l.prefill_chunk),
            gpu_experts: first("gpu_experts", l.gpu_experts.unwrap().into()) as u32,
            ple_queue_depth: first("ple_queue_depth", l.ple_queue_depth.into()) as u32,
            kv_v: l.kernels.kv_v,
            gpu_mib: l.gpu_mib,
            host_headroom_mib: l.host_headroom_mib,
            prefetch_experts: l.kernels.prefetch_experts,
            map_embedding: l.map_embedding,
            prefill_loan: l.kernels.prefill_loan,
            serving: l.profile.serving,
        }
    }
    pub fn get(&self, key: &str) -> u64 {
        match key {
            "threads" => self.threads,
            "prefill_chunk" => self.prefill_chunk,
            "prefill_loan" => self.prefill_loan.into(),
            "gpu_experts" => self.gpu_experts.into(),
            "ple_queue_depth" => self.ple_queue_depth.into(),
            _ => unreachable!("unknown tuning option {key}"),
        }
    }
    pub fn set(&mut self, key: &str, value: u64) {
        match key {
            "threads" => self.threads = value,
            "prefill_chunk" => self.prefill_chunk = value,
            "prefill_loan" => self.prefill_loan = value != 0,
            "gpu_experts" => self.gpu_experts = value as u32,
            "ple_queue_depth" => self.ple_queue_depth = value as u32,
            _ => unreachable!("unknown tuning option {key}"),
        }
    }
}

pub(super) const AXES: [&str; 5] = [
    "prefill_chunk",
    "prefill_loan",
    "gpu_experts",
    "threads",
    "ple_queue_depth",
];

/// The base case, then every other panel value on its own.
pub(super) fn cases(base: Settings, panel: &Value) -> Vec<Settings> {
    let mut out = vec![base];
    for key in AXES {
        for value in panel[key].as_array().into_iter().flatten().skip(1) {
            let mut s = base;
            s.set(key, value.as_u64().unwrap());
            out.push(s);
        }
    }
    out
}

pub(super) struct Trial {
    pub settings: Settings,
    pub samples: Vec<Value>,
    pub rejected: Option<String>,
    /// Too far behind to win. Later rounds skip it.
    pub pruned: bool,
    /// Samples repeated next to the combined case, only used for `drift`.
    pub rematch: Vec<Value>,
    /// Factor from this case's measurement time to that of the first rounds.
    pub drift: f64,
}

fn values(samples: &[Value], name: &str) -> Vec<f64> {
    samples.iter().filter_map(|s| s[name].as_f64()).collect()
}

fn seconds(samples: &[Value]) -> Option<f64> {
    let median = |name| spud_control::median(values(samples, name));
    (!samples.is_empty()).then(|| request_seconds(median("prefill_tps"), median("decode_tps")))
}

impl Trial {
    pub fn new(settings: Settings) -> Self {
        Self {
            settings,
            samples: vec![],
            rejected: None,
            pruned: false,
            rematch: vec![],
            drift: 1.,
        }
    }
    pub fn active(&self) -> bool {
        self.rejected.is_none() && !self.pruned
    }
    pub fn median(&self, name: &str) -> f64 {
        spud_control::median(values(&self.samples, name))
    }
    pub fn lowest(&self, name: &str) -> f64 {
        values(&self.samples, name)
            .into_iter()
            .fold(f64::INFINITY, f64::min)
    }
    fn seconds(&self) -> Option<f64> {
        seconds(&self.samples)
    }
    pub fn score(&self) -> Option<f64> {
        let seconds = self.seconds().filter(|_| self.rejected.is_none())?;
        Some(seconds * self.drift)
    }
}

/// Drop clear losers after the first round. Rounds agree within about 1%, so
/// 5% is well outside the noise. Each case only competes with the base case
/// and its own option. A big win on one option says nothing about the rest,
/// which were all measured without it.
pub(super) fn prune(trials: &mut [Trial]) {
    let Some(base) = trials.first().map(|t| t.settings) else {
        return;
    };
    let rows: Vec<_> = trials
        .iter()
        .map(|t| {
            let key = AXES
                .iter()
                .find(|k| t.settings.get(k) != base.get(k))
                .copied();
            (key, t.score())
        })
        .collect();
    // The base case anchors every comparison and always stays.
    for (t, (key, score)) in trials.iter_mut().zip(&rows).skip(1) {
        let best = rows
            .iter()
            .filter(|(k, _)| k.is_none() || k == key)
            .filter_map(|r| r.1)
            .fold(f64::INFINITY, f64::min);
        t.pruned |= score.is_some_and(|s| crate::native::optimize::sweep::prune_score(s, best));
    }
}

/// Fully measured cases with their scores.
fn usable(trials: &[Trial]) -> Vec<(usize, f64)> {
    trials
        .iter()
        .enumerate()
        .filter(|(_, t)| !t.pruned)
        .filter_map(|(i, t)| Some((i, t.score()?)))
        .collect()
}

/// A pruned case is slower, not broken. Once everything better has been
/// rejected, bring such cases back. The caller owes them the skipped rounds.
pub(super) fn revive(trials: &mut [Trial]) -> Vec<usize> {
    if trials.iter().any(Trial::active) {
        return vec![];
    }
    let mut back = vec![];
    for (i, t) in trials.iter_mut().enumerate() {
        if t.rejected.is_none() {
            t.pruned = false;
            back.push(i);
        }
    }
    back
}

/// Choose each option from its own comparison against the base case. Within
/// a tie, keep fewer experts for more VRAM room and otherwise the default.
/// An option without a usable case follows the best remaining case.
pub(super) fn combine(trials: &[Trial]) -> Option<Settings> {
    let base = trials.first()?.settings;
    let usable = usable(trials);
    let best = usable.iter().min_by(|a, b| a.1.total_cmp(&b.1))?.0;
    let mut chosen = trials[best].settings;
    for key in AXES {
        let rows: Vec<_> = usable
            .iter()
            .map(|&(i, score)| (trials[i].settings, score))
            .filter(|(s, _)| AXES.iter().all(|k| *k == key || s.get(k) == base.get(k)))
            .map(|(s, score)| (s.get(key), score))
            .collect();
        let best = rows.iter().map(|r| r.1).fold(f64::INFINITY, f64::min);
        let mut tied = rows.iter().filter(|r| r.1 <= best * TIE).map(|r| r.0);
        let pick = if key == "gpu_experts" {
            tied.min()
        } else {
            // The base case comes first when it is among the ties.
            tied.next()
        };
        if let Some(value) = pick {
            chosen.set(key, value);
        }
    }
    Some(chosen)
}

/// Every case within the tie margin of the fastest is as good. Prefer the
/// combined case, then fewer experts, then the one closest to the defaults.
pub(super) fn winner(trials: &[Trial], combined: Settings) -> Option<usize> {
    let scores = usable(trials);
    let best = scores.iter().map(|s| s.1).fold(f64::INFINITY, f64::min);
    scores
        .into_iter()
        .filter(|s| s.1 <= best * TIE)
        .map(|s| s.0)
        .min_by_key(|&i| {
            let s = trials[i].settings;
            (s != combined, s.gpu_experts, i)
        })
}

/// The combined case ran later than the others. Its rival ran again next to
/// it, so the rival's change between both times is drift. Remove it from the
/// combined score and keep the rival's own rounds untouched.
pub(super) fn correct_drift(trials: &mut [Trial], rival: usize, late: Vec<Value>) {
    let early = trials[rival].seconds();
    trials[rival].rematch = late;
    let again = seconds(&trials[rival].rematch);
    if let (Some(early), Some(again), Some(last)) = (early, again, trials.last_mut()) {
        last.drift = early / again;
    }
}
