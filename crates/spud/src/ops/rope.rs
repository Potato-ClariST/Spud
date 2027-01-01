use super::*;
use spud_format::PositionEncoding;
mod prefix;
pub use prefix::{Prefix, Stripe};

/// A target layer writes only its uncommitted K/V rows. Rotation and optional
/// per-head normalization can be fused with that write or skipped entirely.
pub struct Qkv {
    pub data: [Span; 3],
    pub gains: [Option<Span>; 2],
    pub value_norm: Option<norm::Norm>,
}

#[derive(Clone, Copy)]
pub struct Rope {
    pub layer: TransformerLayer,
    pub mode: PositionEncoding,
    pub freq: Option<Span>,
    pub scale: f32,
    pub norm: Option<norm::Norm>,
    /// Values of `tabulate` for the same layer kind and rows.
    pub table: Option<Span>,
}
impl Rope {
    pub fn unrotated(layer: TransformerLayer, norm: Option<norm::Norm>) -> Self {
        Self {
            layer,
            mode: PositionEncoding::NoPe,
            freq: None,
            scale: 1.,
            norm,
            table: None,
        }
    }

    pub fn stage(
        &self,
        g: &Gpu,
        inputs: Qkv,
        cache: kv::Cache,
        first: usize,
        rows: usize,
        _verify: bool,
    ) -> Result<()> {
        let Qkv {
            data: [q, k, v],
            gains,
            value_norm,
        } = inputs;
        let l = self.layer;
        #[cfg(feature = "matrix-trial")]
        if (g.policy.decode.position || g.policy.matrix.rows)
            && rows == 1
            && !_verify
            && !g.capturing()
            && value_norm.is_none()
            && self.stage_one(g, [q, k, v], gains, cache)?
        {
            return Ok(());
        }
        if self.rotary() > 0 || self.norm.is_some() {
            self.apply(g, q, l.heads, first, rows, gains[0])?;
            self.apply(g, k, l.kv, first, rows, gains[1])?;
        }
        if let Some(n) = value_norm {
            Self::unrotated(l, Some(n)).apply(g, v, l.kv, first, rows, None)?;
        }
        cache.stage(g, k, v, rows)
    }

    /// Decode consumes rotated Q and one pending Q8 row. The live cache
    /// advances only at the ordinary commit point. K is disposable here.
    #[cfg(feature = "matrix-trial")]
    pub fn stage_one(
        &self,
        g: &Gpu,
        [q, k, v]: [Span; 3],
        [q_gain, k_gain]: [Option<Span>; 2],
        cache: kv::Cache,
    ) -> Result<bool> {
        let l = self.layer;
        let (Some(qg), Some(kg), Some(norm)) = (q_gain, k_gain, self.norm) else {
            return Ok(false);
        };
        if (l.heads, l.kv, l.dim) != (32, 2, 128)
            || l.tied_kv
            || norm.layer
            || !norm.eps.is_finite()
            || norm.eps <= 0.
            || !norm.offset.is_finite()
            || cache.bytes != l.row_bytes()
            || cache.bytes != 544
            || (cfg!(test)
                && (std::env::var_os("SPUD_PPL_Q8_FP32").is_some()
                    || std::env::var_os("SPUD_PPL_ROPE_STEP").is_some()))
        {
            return Ok(false);
        }
        let angles = match (self.mode, self.table) {
            (PositionEncoding::NoPe, _) => None,
            (PositionEncoding::AdjacentRope, Some(t))
                if l.rotary == l.dim
                    && t.size() >= Self::table_bytes(l, 1)
                    && u64::from(t).is_multiple_of(8) =>
            {
                Some(t)
            }
            _ => return Ok(false),
        };
        // All scratch spans and the cache are distinct allocations.
        ensure!(
            q.size() >= l.heads * l.dim * 4
                && k.size().min(v.size()) >= l.kv * l.dim * 4
                && qg.size().min(kg.size()) >= l.dim * 4
                && cache.pending.size() >= cache.bytes
        );
        launch!(
            g,
            c"dec_position128",
            l.heads + 2 * l.kv,
            64,
            q,
            k,
            v,
            qg,
            kg,
            ptr(angles),
            cache.pending,
            l.heads as u32,
            l.kv as u32,
            norm.eps.to_bits(),
            norm.offset.to_bits()
        );
        Ok(true)
    }

    fn rotary(&self) -> usize {
        if self.mode == PositionEncoding::NoPe {
            0
        } else {
            self.layer.rotary
        }
    }
    /// Bytes of the angles of one tile.
    pub fn table_bytes(layer: TransformerLayer, rows: usize) -> usize {
        rows * layer.rotary * 4
    }
    /// Stores the cosine and sine of every position and pair. The results are
    /// those `apply` computes itself, once instead of per head and layer.
    pub fn tabulate(&self, g: &Gpu, out: Span, first: usize, rows: usize) -> Result<()> {
        let l = self.layer;
        let pairs = self.rotary() / 2;
        ensure!(
            pairs > 0
                && rows > 0
                && l.rotary <= l.dim
                && l.rotary.is_multiple_of(2)
                && first
                    .checked_add(rows - 1)
                    .is_some_and(|last| u32::try_from(last).is_ok())
                && rows <= out.size() / 4 / l.rotary
                && self.freq.is_none_or(|s| s.size() >= l.rotary * 2)
        );
        let denom = if self.mode == PositionEncoding::ProportionalNeoX {
            l.dim
        } else {
            l.rotary
        };
        grid!(
            g,
            c"op_rope_table",
            pairs.div_ceil(64),
            rows,
            64,
            out,
            ptr(self.freq),
            pairs as u32,
            denom as u32,
            first as u32,
            l.base.to_bits(),
            self.scale.to_bits()
        );
        Ok(())
    }
    pub fn apply(
        &self,
        g: &Gpu,
        x: Span,
        heads: usize,
        first: usize,
        rows: usize,
        gain: Option<Span>,
    ) -> Result<()> {
        let l = self.layer;
        let d = l.dim;
        ensure!(
            matches!(d, 64 | 128 | 256 | 512)
                && prefix::fits(x, heads, rows, d, first, 1)
                && l.rotary <= d
                && l.rotary.is_multiple_of(2)
                && self.freq.is_none_or(|s| s.size() >= l.rotary * 2)
                && gain.is_none_or(|s| s.size() >= d * 4)
                && l.base.is_finite()
                && l.base > 1.
                && self.scale.is_finite()
                && self.scale > 0.
        );
        let (eps, offset) = self.norm.map_or((0., 0.), |n| (n.eps, n.offset));
        ensure!(eps.is_finite() && eps >= 0. && offset.is_finite());
        let rotary = self.rotary();
        let stock = cfg!(test) && std::env::var_os("SPUD_PPL_ROPE_STEP").is_some();
        let table = self.table.filter(|_| rotary > 0 && !stock);
        ensure!(table.is_none_or(|t| t.size() >= Self::table_bytes(l, rows)));
        grid!(
            g,
            c"op_rope",
            heads,
            rows,
            d / 2,
            x,
            ptr(gain),
            ptr(self.freq),
            heads as u32,
            d as u32,
            rotary as u32,
            first as u32,
            l.base.to_bits(),
            self.scale.to_bits(),
            match self.mode {
                PositionEncoding::NoPe | PositionEncoding::AdjacentRope => 0u32,
                PositionEncoding::NeoX => 1u32,
                PositionEncoding::ProportionalNeoX => 2u32,
            },
            u32::from(stock),
            eps.to_bits(),
            offset.to_bits(),
            ptr(table)
        );
        Ok(())
    }
}
