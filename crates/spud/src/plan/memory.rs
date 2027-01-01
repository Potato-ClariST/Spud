//! Byte accounting shared by the model planners and the live loaders.
use super::tiers::{Budget, LayerTier, SHARED_MARGIN};
use anyhow::{Context, Result};

impl Budget {
    pub(super) fn reserve(self, gpu: u64, host: u64) -> Result<Self> {
        Ok(Self {
            gpu: self
                .gpu
                .checked_sub(gpu)
                .context("insufficient GPU workspace")?,
            host: self
                .host
                .checked_sub(host)
                .context("insufficient host workspace")?,
            ..self
        })
    }

    pub(crate) fn room(&self, tier: LayerTier) -> u64 {
        match tier {
            LayerTier::Vram => self.gpu,
            LayerTier::Mapped => self.mapped.min(self.host),
            LayerTier::Pageable => self.host,
        }
    }

    // Debit whole units. A zero-width layer has no experts. Clipping before
    // multiplication also bounds the product by both applicable budgets.
    pub(super) fn take(&mut self, tier: LayerTier, width: u64, demand: usize) -> usize {
        let count = fit_units(self.room(tier), width, demand);
        let bytes = width * count as u64;
        match tier {
            LayerTier::Vram => self.gpu -= bytes,
            LayerTier::Mapped => {
                self.mapped -= bytes;
                self.host -= bytes;
            }
            LayerTier::Pageable => self.host -= bytes,
        }
        count
    }

    // Single tensors, layers and metadata are all-or-nothing reservations.
    pub(super) fn charge(&mut self, tier: LayerTier, bytes: u64) -> Result<()> {
        if bytes == 0 || self.take(tier, bytes, 1) == 1 {
            return Ok(());
        }
        anyhow::bail!(match tier {
            LayerTier::Vram => "insufficient VRAM",
            LayerTier::Mapped => "insufficient mapped RAM",
            LayerTier::Pageable => "insufficient host RAM",
        })
    }

    pub(super) fn place(&mut self, bytes: u64, cpu: bool) -> Result<LayerTier> {
        use LayerTier::*;
        let tier = if !cpu && bytes <= self.room(Vram) {
            Vram
        } else if !cpu && bytes <= self.room(Mapped) {
            Mapped
        } else {
            Pageable
        };
        self.charge(tier, bytes)?;
        Ok(tier)
    }

    // Check the actual next allocation. The plan already reserved the DXGI
    // margin and other owners, so do not subtract them again at every upload.
    #[cfg(feature = "hip")]
    pub(crate) fn live(r: &crate::hip::Readings, headroom: u64) -> Self {
        Self {
            gpu: super::GpuPressure::live_room(r, 0),
            mapped: r.dxgi_shared_budget.saturating_sub(r.dxgi_shared_used),
            host: r.host_free.saturating_sub(headroom),
        }
    }
}

pub(super) fn shared_room(budget: u64, used: u64, total: Option<u64>) -> u64 {
    budget
        .min(total.map_or(u64::MAX, |n| n / 2))
        .saturating_sub(used)
        .saturating_sub(SHARED_MARGIN)
}

// Iterate one logical expert ID across all layers before advancing. Preserve
// zero-width layers in prefix tables so layer addressing never changes.
pub(super) fn expert_order(widths: &[u64], count: usize) -> impl Iterator<Item = (usize, u64)> {
    (0..count).flat_map(move |_| widths.iter().copied().enumerate())
}

pub(super) fn fit_prefix(prefix: &[u64], available: u64) -> usize {
    debug_assert_eq!(prefix.first(), Some(&0));
    prefix.partition_point(|&bytes| bytes <= available) - 1
}

pub(crate) fn fit_units(available: u64, width: u64, demand: usize) -> usize {
    available.checked_div(width).unwrap_or(0).min(demand as u64) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use LayerTier::*;

    #[test]
    fn tier_debits_and_failures_share_one_host_pool() -> Result<()> {
        let mut b = Budget {
            gpu: 32,
            mapped: 40,
            host: 60,
        }
        .reserve(8, 12)?;
        assert_eq!(b.place(24, false)?, Vram);
        assert_eq!(b.place(32, false)?, Mapped);
        assert_eq!(b.place(12, false)?, Pageable);
        assert_eq!(b.room(Mapped), 4);
        assert!(b.charge(Mapped, 5).is_err());
        assert!(b.place(5, false).is_err());
        assert_eq!((b.gpu, b.mapped, b.host), (0, 8, 4));
        assert_eq!(b.place(4, true)?, Pageable);
        assert_eq!(b.room(Mapped), 0);
        assert!(b.reserve(1, 0).is_err());
        assert_eq!(shared_room(u64::MAX, 100, Some(120)), 0);
        assert_eq!(shared_room(SHARED_MARGIN + 12, 4, None), 8);
        Ok(())
    }

    #[test]
    fn mapped_suffix_matches_individual_mixed_layer_debits() -> Result<()> {
        for host in [0, 7, 29, 72, 128] {
            for mapped in 0..=128 {
                let mut groups = Budget {
                    gpu: 0,
                    host,
                    mapped,
                };
                let mut singles = groups;
                for (width, demand) in [(7, 3), (11, 2), (3, 4), (5, 6)] {
                    let n = groups.take(Mapped, width, demand);
                    let count = (0..demand)
                        .take_while(|_| singles.charge(Mapped, width).is_ok())
                        .count();
                    assert_eq!(
                        (n, groups.mapped, groups.host),
                        (count, singles.mapped, singles.host)
                    );
                }
                assert_eq!(groups.take(Mapped, 0, 256), 0);
                groups.charge(Pageable, singles.host)?;
                assert_eq!(groups.host, 0);
            }
        }
        Ok(())
    }

    #[test]
    fn whole_experts_keep_mixed_sizes_and_layer_indices() {
        assert_eq!(
            expert_order(&[7, 0, 11], 2).collect::<Vec<_>>(),
            [(0, 7), (1, 0), (2, 11), (0, 7), (1, 0), (2, 11)]
        );
        assert_eq!(expert_order(&[0; 2], 0).count(), 0);
        let prefix = [0, 7, 18, 25, 36];
        for bytes in 0..=40 {
            assert_eq!(
                fit_prefix(&prefix, bytes),
                prefix[1..].iter().filter(|&&p| p <= bytes).count()
            );
        }
        assert_eq!(fit_units(u64::MAX, 0, 6), 0);
        assert_eq!(fit_units(u64::MAX, 1, 6), 6);
        assert_eq!(fit_units(21, 11, 3), 1);
    }
}
