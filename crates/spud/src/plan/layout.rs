use anyhow::{Context, Result, ensure};

/// Exact extents for one cache bank, including scales already in the row.
/// A zero window means global attention. Direct append has no staging rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvRows {
    pub(crate) bytes: usize,
    pub(crate) window: usize,
    pub(crate) live: usize,
    pub(crate) pending: usize,
}

impl KvRows {
    pub(crate) fn append(bytes: usize, ctx: usize) -> Result<Self> {
        ensure!(bytes > 0 && ctx > 0, "empty KV cache");
        Ok(Self {
            bytes,
            window: 0,
            live: ctx.checked_mul(bytes).context("live KV size overflow")?,
            pending: 0,
        })
    }

    /// Even a short sliding ring needs a full tile of uncommitted rows.
    pub(crate) fn staged(bytes: usize, ctx: usize, tile: usize, window: usize) -> Result<Self> {
        ensure!(tile > 0, "empty KV tile");
        let window = window.min(ctx);
        let retained = if window == 0 { ctx } else { window };
        let pending = tile
            .checked_mul(bytes)
            .context("pending KV size overflow")?;
        // op_commit indexes pending bytes and ring positions with 32-bit values.
        ensure!(
            u32::try_from(pending).is_ok() && u32::try_from(window).is_ok(),
            "KV staging exceeds the device index range"
        );
        Ok(Self {
            window,
            pending,
            ..Self::append(bytes, retained)?
        })
    }

    /// Admission is against the logical context, even for sliding rings.
    /// HIP receives both the absolute position and the count as 32-bit values.
    #[cfg(any(feature = "hip", test))]
    pub(crate) fn fits(first: usize, rows: usize, ctx: usize, tile: usize) -> bool {
        rows > 0
            && rows <= tile
            && first
                .checked_add(rows)
                .is_some_and(|end| end <= ctx && u32::try_from(end).is_ok())
    }
}

/// Packed KV cache blocks, including each block's scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Encoding {
    Q8,
    Q4,
    Nvfp4,
}

impl Encoding {
    fn block(self) -> (u64, u64) {
        // (elements, bytes) for the runtime cache, independent of weight formats.
        match self {
            Self::Q8 => (32, 34),
            Self::Q4 => (32, 18),
            Self::Nvfp4 => (16, 9),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct KvLayout {
    pub(super) heads: u64,
    pub(super) width: u64,
    pub(super) key: Encoding,
    pub(super) value: Encoding,
    pub(super) alignment: u64,
}

impl KvLayout {
    /// Returns (key bytes, value bytes) for one layer's retained positions.
    /// Each head contains whole blocks. Pack all heads together per position,
    /// then round K and V independently to the requested byte alignment.
    /// An alignment of 1 leaves both rows tightly packed.
    pub(super) fn bytes(self, positions: u64) -> Result<(u64, u64)> {
        ensure!(
            self.heads > 0 && self.width > 0 && positions > 0,
            "KV heads, width and positions must be nonzero"
        );
        ensure!(
            self.alignment.is_power_of_two(),
            "KV row alignment must be a power of two"
        );
        let side = |encoding: Encoding| -> Result<u64> {
            let (elements, bytes) = encoding.block();
            ensure!(
                self.width.is_multiple_of(elements),
                "KV head width {} must be a multiple of {elements} for {encoding:?}",
                self.width
            );
            (self.width / elements)
                .checked_mul(self.heads)
                .and_then(|blocks| blocks.checked_mul(bytes))
                .and_then(|row| row.checked_next_multiple_of(self.alignment))
                .and_then(|stride| stride.checked_mul(positions))
                .context("KV byte size overflow")
        };
        let key = side(self.key)?;
        let value = side(self.value)?;
        key.checked_add(value)
            .context("KV layer byte size overflow")?;
        Ok((key, value))
    }
}

#[cfg(test)]
mod tests {
    use super::{Encoding::*, KvLayout, KvRows};

    #[test]
    fn direct_and_staged_kv_reservations() {
        for (format, bytes) in [
            (crate::plan::KvValue::Q8, 1088),
            (crate::plan::KvValue::Q4, 832),
            (crate::plan::KvValue::Nvfp4, 576),
        ] {
            let bank = KvRows::append(format.row_bytes(), 262144).unwrap();
            assert_eq!(
                (bank.live, bank.pending, bank.window),
                (262144 * bytes, 0, 0)
            );
        }
        for ctx in [2047, 2048, 2049, 8192] {
            let ring = KvRows::staged(544, ctx, 4096, 2048).unwrap();
            let global = KvRows::staged(544, ctx, 4096, 0).unwrap();
            let index = KvRows::staged(256, ctx, 4096, 0).unwrap();
            assert_eq!(ring.window, ctx.min(2048));
            assert_eq!(ring.live, ctx.min(2048) * 544);
            assert_eq!(ring.pending, 4096 * 544);
            assert_eq!(global.live + index.live, ctx * 800);
            assert_eq!(global.pending + index.pending, 4096 * 800);
        }
        assert!(KvRows::append(0, 4).is_err());
        assert!(KvRows::append(544, 0).is_err());
        assert!(KvRows::append(544, usize::MAX).is_err());
        assert!(KvRows::staged(544, 8, 0, 0).is_err());
        assert!(KvRows::staged(544, 8, usize::MAX, 0).is_err());
        assert!(KvRows::staged(544, 8, u32::MAX as usize / 544 + 1, 0).is_err());
    }

    #[test]
    fn kv_batch_uses_logical_context_and_tile_limits() {
        assert!(KvRows::fits(2047, 3, 2050, 3));
        assert!(!KvRows::fits(2047, 3, 2049, 3));
        assert!(!KvRows::fits(2047, 3, 2050, 2));
        assert!(!KvRows::fits(2047, 0, 2050, 3));
        assert!(!KvRows::fits(usize::MAX, 1, usize::MAX, 1));
        assert!(!KvRows::fits(u32::MAX as usize, 1, usize::MAX, 1));
    }

    const QWEN4: KvLayout = KvLayout {
        heads: 2,
        width: 256,
        key: Q8,
        value: Q8,
        alignment: 1,
    };

    #[test]
    fn qwen4_cache_formats_match_resident_rows() {
        for (key, value, k, v) in [
            (Q8, Q8, 544, 544),
            (Q8, Q4, 544, 288),
            (Nvfp4, Nvfp4, 288, 288),
        ] {
            let layout = KvLayout {
                key,
                value,
                ..QWEN4
            };
            for n in [1, 2053, 262_144] {
                assert_eq!(layout.bytes(n).unwrap(), (n * k, n * v));
            }
        }
    }

    #[test]
    fn muse_dense_windows_cap_only_local_layers() {
        let layout = KvLayout {
            width: 128,
            ..QWEN4
        };
        let total = |context: u64| {
            let (lk, lv) = layout.bytes(context.min(2048)).unwrap();
            let (gk, gv) = layout.bytes(context).unwrap();
            39 * (lk + lv) + 13 * (gk + gv)
        };
        assert_eq!(total(2047), 52 * 2047 * 544);
        assert_eq!(total(2048), 52 * 2048 * 544);
        assert_eq!(total(2049) - total(2048), 13 * 544);
        assert_eq!(total(32_768), 275_185_664);
    }

    #[test]
    fn align_each_side_after_packing_heads_before_counting_positions() {
        let layout = KvLayout {
            width: 32,
            value: Q4,
            ..QWEN4
        };
        assert_eq!(layout.bytes(1).unwrap(), (68, 36));
        let padded = KvLayout {
            alignment: 16,
            ..layout
        };
        assert_eq!(padded.bytes(3).unwrap(), (240, 144));
    }

    #[test]
    fn reject_partial_blocks_even_if_heads_together_fill_one() {
        let small = KvLayout {
            width: 16,
            key: Nvfp4,
            value: Nvfp4,
            ..QWEN4
        };
        assert_eq!(small.bytes(1).unwrap(), (18, 18));
        for layout in [
            KvLayout { key: Q8, ..small },
            KvLayout { value: Q4, ..small },
            KvLayout { width: 8, ..small },
        ] {
            assert!(layout.bytes(1).is_err());
        }
    }

    #[test]
    fn reject_invalid_dimensions_and_overflow() {
        for layout in [
            KvLayout { heads: 0, ..QWEN4 },
            KvLayout { width: 0, ..QWEN4 },
            KvLayout {
                alignment: 0,
                ..QWEN4
            },
            KvLayout {
                alignment: 3,
                ..QWEN4
            },
            KvLayout {
                heads: u64::MAX,
                ..QWEN4
            },
            KvLayout {
                heads: 1,
                width: u64::MAX - 31,
                ..QWEN4
            },
            KvLayout {
                heads: u64::MAX / 34,
                width: 32,
                alignment: 64,
                ..QWEN4
            },
        ] {
            assert!(layout.bytes(1).is_err());
        }
        assert!(QWEN4.bytes(0).is_err());
        assert!(QWEN4.bytes(u64::MAX).is_err());
        // Either side fits on its own, but the layer's total does not.
        assert!(QWEN4.bytes(u64::MAX / 544).is_err());
    }
}
