//! Isolated placement feedback shared by expert-count and byte-budget probes.
//! A saved cap is a hint only. All candidates still get a live scan.
use super::*;

pub(super) struct Schedule {
    fixed: std::vec::IntoIter<u64>,
    step: u64,
    low: u64,
    high: u64,
    good: Option<u64>,
    seen: Vec<u64>,
}

impl Schedule {
    pub fn new(counts: Vec<u64>) -> Result<Self> {
        let step = std::env::var("SPUD_MATRIX_STEP").map_or(Ok(0), |v| v.parse::<u64>())?;
        ensure!(!counts.is_empty() && counts.windows(2).all(|v| v[0] < v[1]));
        ensure!(step == 0 || counts.len() == 2);
        Ok(Self {
            low: counts[0],
            high: *counts.last().unwrap(),
            fixed: counts.into_iter(),
            step,
            good: None,
            seen: vec![],
        })
    }

    pub fn first(&mut self) -> Option<u64> {
        if self.step == 0 {
            self.fixed.next()
        } else {
            Some(self.high)
        }
    }

    pub fn next(
        &mut self,
        at: u64,
        healthy: bool,
        shortage: u64,
        unit: u64,
    ) -> Result<Option<u64>> {
        if self.step == 0 {
            return Ok(if healthy || shortage == 0 {
                self.fixed.next()
            } else {
                None
            });
        }
        if healthy && self.seen.is_empty() && std::env::var_os("SPUD_MATRIX_HINT").is_some() {
            return Ok(None);
        }
        self.seen.push(at);
        let candidate = if healthy {
            if self.good.is_some_and(|g| at < g) {
                return Ok(None);
            }
            self.good = Some(at);
            if self.high.saturating_sub(at) > self.step {
                at + (self.high - at) / 2
            } else {
                // One cheaper neighbour. Use actual throughput for the final choice.
                at.saturating_sub(self.step).max(self.low)
            }
        } else {
            ensure!(
                self.good.is_none_or(|v| v < at),
                "pressure changed under a healthier cap"
            );
            if at == self.low {
                return Ok(None);
            }
            self.high = at - 1;
            if let Some(good) = self.good {
                if at - good <= self.step {
                    return Ok(None);
                }
                good + (at - good) / 2
            } else {
                // A displaced slab sets a conservative first step, not a permanent limit.
                let backoff = shortage.div_ceil(unit.max(1)).max(self.step);
                at.saturating_sub(backoff).max(self.low)
            }
        };
        Ok((self.seen.len() < 5 && !self.seen.contains(&candidate)).then_some(candidate))
    }
}

pub(super) fn pressure() -> Result<Value> {
    let r = hip::readings()?;
    Ok(
        json!({"hip_free":r.hip_free,"dxgi_budget":r.dxgi_budget,"dxgi_used":r.dxgi_used,
             "arch":r.arch,"device_id":r.device_id,"driver":r.display_driver}),
    )
}

pub(super) fn deficit(v: &Value, floor: u64) -> u64 {
    let get = |k: &str| v[k].as_u64().unwrap_or(0);
    floor.saturating_sub(get("hip_free")).max(search::shortfall(
        get("dxgi_budget"),
        get("dxgi_used"),
        floor,
    ))
}

#[test]
fn feedback_uses_live_units_and_stops_on_inconsistent_pressure() -> Result<()> {
    let mut p = Schedule::new(vec![80, 200])?;
    p.step = 10;
    assert_eq!(p.first(), Some(200));
    assert_eq!(p.next(200, false, 1200, 20)?, Some(140));
    assert_eq!(p.next(140, true, 0, 20)?, Some(169));
    assert_eq!(p.next(169, false, 25, 20)?, Some(154));
    assert!(p.next(140, false, 25, 20).is_err());
    let v = json!({"hip_free":20,"dxgi_budget":100,"dxgi_used":102});
    assert_eq!(deficit(&v, 12), 14);
    Ok(())
}
