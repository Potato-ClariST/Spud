use super::*;
#[derive(Debug)]
pub(in crate::resident) enum MemoryPressure {
    Dxgi,
    Host,
}

impl MemoryPressure {
    pub fn message(&self) -> &'static str {
        match self {
            Self::Dxgi => "live DXGI budget exceeded",
            Self::Host => "host headroom exhausted",
        }
    }
}

impl std::fmt::Display for MemoryPressure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for MemoryPressure {}

pub(in crate::resident) fn guard(r: &hip::Readings, headroom: u64) -> Result<()> {
    if r.dxgi_used > r.dxgi_budget || r.dxgi_shared_used > r.dxgi_shared_budget {
        return Err(anyhow::Error::new(MemoryPressure::Dxgi)
            .context(format!("live DXGI budget exceeded: {}", json!(r))));
    }
    guard_host(r, headroom)
}

/// For callers that answer an overdrawn DXGI budget with fewer GPU experts.
pub(in crate::resident) fn guard_host(r: &hip::Readings, headroom: u64) -> Result<()> {
    ensure!(r.host_free >= headroom, MemoryPressure::Host);
    Ok(())
}
