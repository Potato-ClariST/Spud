//! Stage A. Find the largest expert count whose memory all stays in VRAM.
use super::*;
#[cfg(all(test, feature = "matrix-trial"))]
mod isolated;
use crate::native::optimize::sweep;
use crate::resident::{
    bandwidth::{self, scan},
    run::MemoryPressure,
};

/// Stop once the healthy and spilled counts are this close. A finer search
/// costs another load or two for less than 1% of the request time.
const STEP: u64 = 100;
/// Greedy tokens decoded before a second scan.
const BURST: usize = 64;

#[derive(Clone, Debug, Serialize)]
pub(super) struct Health {
    pub gpu_experts: u64,
    pub min_gpu_gb_s: f64,
    pub head_ratio: Option<f64>,
    pub slow_bytes: u64,
    #[cfg(all(test, feature = "matrix-trial"))]
    scans: Vec<scan::Scan>,
    pub min_dxgi_margin_mib: u64,
    pub decode_tps: Option<f64>,
    pub load_s: f64,
    pub rejected: Option<String>,
}

pub(super) struct Found {
    pub worker: Worker,
    pub health: Health,
    /// Lowest count the loaded worker can expose without another load.
    pub mirror: u64,
    pub probes: Vec<Health>,
    pub reference: f64,
}

impl Health {
    fn new(gpu_experts: u64, load_s: f64) -> Self {
        Self {
            gpu_experts,
            min_gpu_gb_s: f64::INFINITY,
            head_ratio: None,
            slow_bytes: 0,
            #[cfg(all(test, feature = "matrix-trial"))]
            scans: Vec::new(),
            min_dxgi_margin_mib: u64::MAX,
            decode_tps: None,
            load_s,
            rejected: None,
        }
    }
}

/// Without a lower count there is nothing to mirror. A plan with a pageable
/// suffix rejects even an empty mirror.
fn mirror_from(n: u64, low: u64) -> Option<usize> {
    (low < n).then_some(low as usize)
}

#[test]
fn an_empty_mirror_is_not_requested() {
    assert_eq!(mirror_from(3300, 3060), Some(3060));
    assert_eq!(mirror_from(3300, 3300), None);
    assert_eq!(mirror_from(0, 0), None);
}

/// Another program can lower the budget between two loads, so the next count
/// may no longer fit the plan. That rejects the count like a spill does. Pinned
/// counts, RAM shortages and device errors end the search.
fn shortage(e: anyhow::Error, pinned: bool) -> Result<(String, u64)> {
    match e.downcast_ref::<plan::GpuShort>() {
        Some(short) if !pinned => Ok((format!("{e:#}"), short.0)),
        _ => Err(e),
    }
}

fn load(server: &mut Server, pack: Model, n: u64, low: u64) -> Result<(Worker, u64)> {
    // Keep the widest host mirror that fits next to the expert suffix.
    let mut lows = tune::expert_panel(n, low);
    lows.sort_unstable();
    let mut mirror = n;
    for low in lows {
        server.limits.mirror_from = Some(low as usize);
        if server.checked_placement(&pack).is_ok() {
            mirror = low;
            break;
        }
    }
    server.limits.mirror_from = mirror_from(n, mirror);
    let (worker, _, _) = Worker::load_attempt(server, pack, None, &mut 0)?;
    Ok((worker, mirror))
}

/// Bytes to free so that `floor` stays available, including any overdraft.
pub(super) fn shortfall(budget: u64, used: u64, floor: u64) -> u64 {
    used.saturating_add(floor).saturating_sub(budget)
}

/// Another program can take part of the budget at any time. Never read the
/// GPU while the budget is overdrawn.
fn overdrawn(health: &mut Health, floor: u64) -> Result<Option<(String, u64)>> {
    let r = hip::readings()?;
    let over = r.dxgi_used.saturating_sub(r.dxgi_budget);
    Ok((over > 0).then(|| {
        health.min_dxgi_margin_mib = 0;
        (
            format!("DXGI budget exceeded by {} MiB", over.div_ceil(1 << 20)),
            shortfall(r.dxgi_budget, r.dxgi_used, floor),
        )
    }))
}

#[test]
fn a_lasting_budget_drop_reaches_a_smaller_count() -> Result<()> {
    // Measured on UD-IQ4_XS at 64K with 4,096 rows. The budget drops to
    // 12,288 MiB after the first load, which leaves room for 3,746 experts.
    const EXPERT: u64 = 1_704_000;
    let run = |pinned: bool, broken: bool| {
        let mut seen = vec![];
        let found = sweep::cliff(0, 4945, STEP, |n| {
            seen.push(n);
            if seen.len() == 1 {
                return Ok(Some(569)); // The loaded worker is over budget.
            }
            if n <= 3746 {
                return Ok(None);
            }
            let mut e = anyhow::Error::new(plan::CapacityExceeded("plan".into()));
            if !broken {
                e = e.context(plan::GpuShort((n - 3746) * EXPERT));
            }
            let short = shortage(e.context("loading"), pinned)?;
            Ok(Some(short.1.div_ceil(EXPERT)))
        });
        (found, seen)
    };
    let (found, seen) = run(false, false);
    assert_eq!(seen[..3], [4945, 4376, 3746]);
    assert!(found?.is_some_and(|n| (3646..=3746).contains(&n)));
    // A pinned count stays fixed. Fewer GPU experts cannot fix a RAM shortage.
    for (pinned, broken) in [(true, false), (false, true)] {
        let (found, seen) = run(pinned, broken);
        assert!(found.unwrap_err().is::<plan::CapacityExceeded>());
        assert_eq!(seen, [4945, 4376]);
    }
    let device = shortage(anyhow::anyhow!("device lost"), false);
    assert_eq!(device.unwrap_err().to_string(), "device lost");
    Ok(())
}

#[test]
fn a_shortfall_includes_the_overdraft() {
    assert_eq!(shortfall(100, 50, 20), 0);
    assert_eq!(shortfall(100, 90, 20), 10);
    assert_eq!(shortfall(100, 130, 20), 50);
}

/// Returns the reason for a rejection and the bytes that do not fit.
fn inspect(
    worker: &mut Worker,
    health: &mut Health,
    reference: f64,
    floor: u64,
) -> Result<Option<(String, u64)>> {
    if let Some(reason) = overdrawn(health, floor)? {
        return Ok(Some(reason));
    }
    worker.rt.recall()?;
    let scan = scan::allocations(&worker.rt, reference)?;
    #[cfg(all(test, feature = "matrix-trial"))]
    health.scans.push(scan.clone());
    let r = hip::readings()?;
    let free = r.dxgi_budget.saturating_sub(r.dxgi_used);
    let short = shortfall(r.dxgi_budget, r.dxgi_used, floor);
    health.min_gpu_gb_s = health.min_gpu_gb_s.min(scan.min_gb_s);
    health.slow_bytes = health.slow_bytes.max(scan.slow_bytes);
    health.min_dxgi_margin_mib = health.min_dxgi_margin_mib.min(free >> 20);
    Ok(if scan.slow_bytes > 0 {
        Some((
            format!(
                "{} MiB of VRAM reads at {:.0} GB/s, reference {reference:.0} GB/s",
                scan.slow_bytes >> 20,
                scan.min_gb_s
            ),
            scan.slow_bytes,
        ))
    } else {
        (short > 0).then(|| {
            (
                format!("DXGI margin {} MiB, need {}", free >> 20, floor >> 20),
                short,
            )
        })
    })
}

fn check(
    worker: &mut Worker,
    health: &mut Health,
    reference: f64,
    floor: u64,
) -> Result<Option<(String, u64)>> {
    if let Some(reason) = inspect(worker, health, reference, floor)? {
        return Ok(Some(reason));
    }
    let probe = bandwidth::check(
        &mut worker.rt,
        worker.draft.as_ref(),
        worker.gpu_experts,
        false,
    )?;
    health.head_ratio = probe.head_ratio;
    if !probe.slow_regions.is_empty() || probe.head_ratio.is_some_and(|r| r < 0.75) {
        return Ok(Some(("slow output head, draft or scratch".into(), 0)));
    }
    worker.bandwidth = probe;
    // The first request touches lazily allocated buffers. Decode briefly,
    // then make sure everything is still resident.
    let prompt = "Explain how a hash map handles collisions, with an example in Rust.";
    let model = worker.model.clone();
    worker.decode_cap = Some(BURST);
    let result = turn(worker, &input(&model, prompt, BURST));
    worker.decode_cap = None;
    let m = match result {
        Ok((_, m)) => m,
        Err(e) if matches!(e.downcast_ref(), Some(MemoryPressure::Dxgi)) => {
            // The budget may have recovered since, so the amount is unknown.
            return Ok(Some(
                overdrawn(health, floor)?.unwrap_or((format!("{e}"), floor)),
            ));
        }
        Err(e) => return Err(e),
    };
    health.decode_tps = m["decode_tps"].as_f64();
    // Loans and staging can lower the margin only while decoding.
    let low = m["min_dxgi_margin"].as_u64().unwrap_or(0);
    health.min_dxgi_margin_mib = health.min_dxgi_margin_mib.min(low >> 20);
    if low < floor {
        let reason = format!(
            "DXGI margin fell to {} MiB, need {}",
            low >> 20,
            floor >> 20
        );
        return Ok(Some((reason, floor - low)));
    }
    inspect(worker, health, reference, floor)
}

/// Search between the planner's bounds. A pinned count is never replaced. If
/// it does not fit, a case still has to pass `prove` before it is saved.
pub(super) fn search(server: &mut Server, pack: Model, floor: u64) -> Result<Found> {
    let pinned = u64::from(server.limits.gpu_experts.context("missing expert count")?);
    let range = server.limits.profile.expert_range;
    let [low, high] = range.unwrap_or([pinned; 2]);
    let average = pack
        .inventory
        .tensors
        .iter()
        .filter(|t| t.role == spud_format::graph::Role::Expert)
        .map(|t| t.stored_bytes)
        .sum::<u64>()
        / pack.spec.expert_count() as u64;
    let reference = scan::reference()?;
    eprintln!("VRAM reference {reference:.0} GB/s, searching {low} to {high} GPU experts");
    let mut probes: Vec<Health> = vec![];
    let registration = pack.registration()?;
    let mut pack = Some(pack);
    let mut kept: Option<(Worker, u64)> = None;
    let last = std::cell::Cell::new(0);
    let mut trial = |n: u64| -> Result<Option<u64>> {
        tune_progress(json!({"stage":"probe", "step":probes.len()+1, "gpu_experts":n}));
        last.set(n);
        // Only one worker fits. Its verified file handles move on.
        if let Some((worker, _)) = kept.take() {
            pack = Some(worker.pack);
        }
        let start = Instant::now();
        let mut health = Health::new(n, 0.);
        // Plan against the live budget first. A failed load would consume the
        // model, and the budget can still drop while it runs.
        server.limits.gpu_experts = Some(u32::try_from(n)?);
        server.limits.mirror_from = None;
        let planned = server.checked_placement(pack.as_ref().unwrap());
        let loaded = planned
            .and_then(|_| load(server, pack.take().unwrap(), n, low))
            .with_context(|| format!("loading {n} GPU experts"));
        let bad = match loaded {
            Ok((mut worker, mirror)) => {
                health.load_s = start.elapsed().as_secs_f64();
                let bad = check(&mut worker, &mut health, reference, floor)?;
                kept = Some((worker, mirror));
                bad
            }
            Err(e) => {
                let short = shortage(e, range.is_none())?;
                if pack.is_none() {
                    pack = Some(trials::reopen(server, registration)?);
                }
                health.min_dxgi_margin_mib = 0;
                Some(short)
            }
        };
        let excess = match bad {
            None => {
                eprintln!(
                    "{n} GPU experts fit, slowest read {:.0} GB/s",
                    health.min_gpu_gb_s
                );
                None
            }
            Some((reason, bytes)) => {
                eprintln!("{n} GPU experts do not fit. {reason}");
                health.rejected = Some(reason);
                Some(bytes.div_ceil(average))
            }
        };
        probes.push(health);
        Ok(excess)
    };
    let safe = if range.is_some() {
        sweep::cliff(low, high, STEP, &mut trial)?
            .context("no expert count keeps all weights in VRAM. Close other GPU programs or choose a smaller context")?
    } else {
        if trial(pinned)?.is_some() {
            eprintln!(
                "Keeping the pinned count {pinned}. Only a layout that passes a fresh load can be saved."
            );
        }
        pinned
    };
    // The search may end on a rejected neighbour. Reload the chosen count,
    // which also repeats its checks.
    if last.get() != safe && trial(safe)?.is_some() {
        bail!("{safe} GPU experts no longer fit. Another program is using the GPU, try again");
    }
    let (worker, mirror) = kept.context("no loaded worker")?;
    let health = probes.last().unwrap().clone();
    Ok(Found {
        worker,
        health,
        mirror,
        probes,
        reference,
    })
}

/// Load one case exactly as serve will and repeat the checks. Residency
/// follows the allocation layout, not only the total. A smaller count can
/// spill where a larger one fits.
pub(super) fn prove(
    server: &mut Server,
    pack: Model,
    s: cases::Settings,
    reference: f64,
    floor: u64,
) -> Result<(Worker, Health)> {
    let start = Instant::now();
    let l = &mut server.limits;
    l.gpu_experts = Some(s.gpu_experts);
    l.prefill_chunk = s.prefill_chunk;
    l.kernels.prefill_loan = s.prefill_loan;
    l.threads = Some(s.threads);
    l.ple_queue_depth = s.ple_queue_depth;
    l.mirror_from = None;
    server.configure()?;
    let (mut worker, _, _) = Worker::load_attempt(server, pack, None, &mut 0)
        .with_context(|| format!("loading {} GPU experts", s.gpu_experts))?;
    let mut health = Health::new(s.gpu_experts.into(), start.elapsed().as_secs_f64());
    health.rejected = check(&mut worker, &mut health, reference, floor)?.map(|r| r.0);
    Ok((worker, health))
}
