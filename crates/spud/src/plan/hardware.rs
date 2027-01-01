use super::*;
pub(super) fn mib(n: u64) -> Result<u64> {
    n.checked_mul(MIB).context("MiB value overflows byte count")
}

#[derive(Serialize)]
pub(super) struct Budgets {
    pub(super) readings: Value,
    pub(super) gpu_cap: u64,
    pub(super) gpu_available: u64,
    pub(super) host_headroom: u64,
    pub(super) host_available: u64,
}

pub(super) fn live() -> Result<(Value, u64, u64, u64)> {
    #[cfg(feature = "hip")]
    {
        let r = crate::hip::readings()?;
        // Leave room for WDDM budget changes and slab rounding during load.
        let margin = policy::load_margin(r.dxgi_budget);
        let gpu = r.hip_free.min(
            r.dxgi_budget
                .saturating_sub(r.dxgi_used)
                .saturating_sub(margin),
        );
        let mut readings = json!(r);
        readings["dxgi_margin"] = json!(margin);
        Ok((readings, r.hip_total, gpu, r.host_free))
    }
    #[cfg(not(feature = "hip"))]
    bail!(
        "live planning requires --features hip and ROCM_PATH, or supply both --simulate-*-mib values"
    )
}
/// Early snapshot for serve. Placement takes fresh readings after verification.
#[cfg(feature = "hip")]
pub(crate) fn startup_capacity(limits: &Limits) -> Result<()> {
    let budget = Budgets::new(limits, None)?;
    eprintln!(
        "Startup capacity {}",
        json!({
            "gpu_available": budget.gpu_available, "host_available": budget.host_available,
            "hip_free": budget.readings["hip_free"], "dxgi_budget": budget.readings["dxgi_budget"],
            "dxgi_used": budget.readings["dxgi_used"], "dxgi_margin": budget.readings["dxgi_margin"]
        })
    );
    ensure!(
        budget.gpu_available > 0,
        CapacityExceeded("no usable VRAM after live limits".into())
    );
    ensure!(
        budget.host_available > 0,
        CapacityExceeded("no usable host RAM after headroom".into())
    );
    Ok(())
}

impl Budgets {
    pub(super) fn new(options: &Limits, simulated: Option<(u64, u64)>) -> Result<Self> {
        let (readings, total, free, ram) = match simulated {
            Some((g, h)) => (
                json!({"simulated":true,"gpu_free":mib(g)?,"host_free":mib(h)?}),
                mib(g)?,
                mib(g)?,
                mib(h)?,
            ),
            _ => live()?,
        };
        let gpu_cap = gpu_cap(total, options.gpu_mib)?;
        let host_headroom = mib(options.host_headroom_mib)?;
        Ok(Self {
            readings,
            gpu_cap,
            gpu_available: gpu_cap.min(free),
            host_headroom,
            host_available: options.host_available(ram, 0)?,
        })
    }
}

/// An unavailable non-local reading never authorizes unlimited pinning.
pub(super) fn shared_limit(
    readings: &Value,
    host: u64,
    cap: Option<u64>,
    sim: Option<u64>,
) -> Result<u64> {
    let budget = sim
        .or_else(|| readings["dxgi_shared_budget"].as_u64())
        .or_else(|| {
            readings["host_free"]
                .as_u64()
                .filter(|_| readings["simulated"] == true)
                .map(|n| n / 2)
        })
        .unwrap_or(0);
    // Some drivers report a non-local budget larger than half of
    // physical RAM. Never price a full mapping against that excess.
    let used = readings["dxgi_shared_used"].as_u64().unwrap_or_default();
    Ok(
        memory::shared_room(budget, used, readings["host_total"].as_u64())
            .min(host)
            .min(cap.map(mib).transpose()?.unwrap_or(u64::MAX)),
    )
}
