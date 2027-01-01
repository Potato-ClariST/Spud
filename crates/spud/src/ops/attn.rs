use super::*;
pub struct Attention {
    pub layer: TransformerLayer,
    pub cap: f32,
    pub cache: kv::Cache,
    pub first: usize,
    pub rows: usize,
}
impl Attention {
    #[cfg(test)]
    pub fn run(self, g: &Gpu, q: Span, gate: Option<Span>, work: Span, out: Span) -> Result<()> {
        self.run_mode(g, q, gate, work, out, false)
    }
    pub fn run_mode(
        self,
        g: &Gpu,
        q: Span,
        gate: Option<Span>,
        work: Span,
        out: Span,
        verify: bool,
    ) -> Result<()> {
        self.run_into(g, q, gate, work, out, verify, None, false)
    }
    /// Use the pre-existing output span as a native Q8 row when possible.
    /// Input partials stay separate until every wave has completed its read.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_output(
        self,
        g: &Gpu,
        q: Span,
        gate: Option<Span>,
        work: Span,
        out: Span,
        verify: bool,
        suffix: Option<Span>,
        m: Matrix,
    ) -> Result<linear::Operand> {
        let rows = self.rows;
        ensure!(self.layer.heads.checked_mul(self.layer.dim) == Some(m.k));
        #[cfg(feature = "matrix-trial")]
        if (g.policy.decode.merge_pack || g.policy.matrix.merge)
            && g.window.is_none()
            && rows == 1
            && !verify
            && !g.capturing()
            && self.layer.dim == 128
            && (self.cache.window == 0 || self.cache.window > 496)
            && self.first >= 496
            && self.first < u32::MAX as usize
        {
            let operand = linear::view(g, m, out, 1)?;
            if operand.layout == 0 && u64::from(operand.data).is_multiple_of(4) {
                self.run_into(g, q, gate, work, out, verify, suffix, true)?;
                return Ok(operand);
            }
        }
        self.run_into(g, q, gate, work, out, verify, suffix, false)?;
        linear::pack(g, m, out, work, rows)
    }
    #[cfg(all(test, feature = "matrix-trial"))]
    #[allow(clippy::too_many_arguments)]
    pub fn run_cached(
        self,
        g: &Gpu,
        q: Span,
        gate: Option<Span>,
        work: Span,
        out: Span,
        verify: bool,
        suffix: Option<Span>,
    ) -> Result<()> {
        self.run_into(g, q, gate, work, out, verify, suffix, false)
    }
    #[allow(clippy::too_many_arguments)]
    fn run_into(
        self,
        g: &Gpu,
        q: Span,
        gate: Option<Span>,
        work: Span,
        out: Span,
        verify: bool,
        suffix: Option<Span>,
        _packed: bool,
    ) -> Result<()> {
        let Self {
            layer: l,
            cap,
            cache: c,
            first,
            rows,
        } = self;
        let (h, d) = (l.heads, l.dim);
        ensure!(
            rows > 0
                && l.kv > 0
                && h.is_multiple_of(l.kv)
                && cap.is_finite()
                && cap >= 0.
                && l.scale.is_finite()
        );
        let group = h / l.kv;
        ensure!(group.is_power_of_two() && c.bytes == l.row_bytes());
        let len = if c.window > 0 {
            (first + rows).min(c.window)
        } else {
            first + rows
        };
        let cut = c.live.size() / c.bytes;
        if suffix.is_some() {
            ensure!(
                cfg!(feature = "matrix-trial")
                    && !g.capturing()
                    && c.window == 0
                    && d == 128
                    && c.live.size().is_multiple_of(c.bytes)
            );
        }
        ensure!(
            len <= cut + suffix.map_or(0, |s| s.size() / c.bytes)
                && rows <= c.pending.size() / c.bytes
        );
        let splits = len
            .div_ceil(16)
            .min(if verify { 128 } else { (128 / rows).max(1) });
        let waves = if verify || rows < 4 {
            1
        } else if d <= 256 {
            4
        } else {
            2
        };
        let tile = waves * 16 / group.min(16);
        let banks = group.div_ceil(16);
        let bytes = rows * h * d * 4;
        ensure!(
            bytes <= q.size().min(out.size())
                && gate.is_none_or(|a| a.size() >= bytes)
                && work.size() >= rows * splits * h * (d + 2) * 4
        );
        let (single, tiled) = match d {
            64 => (c"op_wave_64", c"op_attn_64"),
            128 => (c"op_wave_128", c"op_attn_128"),
            256 => (c"op_wave_256", c"op_attn_256"),
            512 => (c"op_wave_512", c"op_attn_512"),
            _ => anyhow::bail!("invalid head width"),
        };
        let kernel = if waves == 1 { single } else { tiled };
        let finish = || -> Result<()> {
            #[cfg(feature = "matrix-trial")]
            if _packed {
                ensure!(rows == 1 && (32..=128).contains(&splits) && d == 128);
                launch!(
                    g,
                    c"dec_merge_pack128",
                    h,
                    128,
                    work,
                    ptr(gate),
                    out,
                    splits as u32
                );
                return Ok(());
            }
            merge(g, work, gate, out, splits, rows * h, d)
        };
        // The pending rows always remain contiguous. A tile which just
        // straddles the cut still reads all committed rows from the prefix.
        #[cfg(feature = "matrix-trial")]
        if let Some(s) = suffix.filter(|_| first > cut) {
            let op = if waves == 1 {
                c"op_wave_suffix128"
            } else {
                c"op_attn_suffix128"
            };
            grid!(
                g,
                op,
                l.kv * splits * banks,
                rows.div_ceil(tile),
                waves * 32,
                q,
                c.live,
                c.pending,
                work,
                first as u32,
                s,
                cut as u32,
                splits as u32,
                rows as u32,
                h as u32,
                l.kv as u32,
                l.scale.to_bits(),
                cap.to_bits()
            );
            return finish();
        }
        grid!(
            g,
            kernel,
            l.kv * splits * banks,
            rows.div_ceil(tile),
            waves * 32,
            q,
            c.live,
            c.pending,
            work,
            if g.capturing() {
                u32::MAX
            } else {
                first as u32
            },
            c.window as u32,
            splits as u32,
            rows as u32,
            h as u32,
            l.kv as u32,
            l.scale.to_bits(),
            cap.to_bits()
        );
        finish()
    }
}

/// How the sums of one split of a query head lie in memory, in FP32 numbers.
#[derive(Clone, Copy)]
pub struct Partial {
    pub stride: usize,
    /// The first of the `d` sums.
    pub values: usize,
    /// The reference maximum, then the mass.
    pub head: usize,
}

/// Gate placement is independent of the partial layout. Multiplying by a
/// rounded sigmoid and dividing by its reciprocal need different FP32 code.
pub enum Gate {
    Multiply(Span, usize),
    Divide(Span, usize),
}

impl Partial {
    fn check(self, splits: usize, heads: usize, d: usize, partials: Span, out: Span) -> Result<()> {
        ensure!(
            (1..=1024).contains(&d)
                && (1..=u32::MAX as usize).contains(&self.stride)
                && (1..=u32::MAX as usize).contains(&splits)
                && heads > 0
                && self.values <= self.stride
                && self.stride - self.values >= d
                && self.head <= self.stride
                && self.stride - self.head >= 2
                && heads <= partials.size() / 4 / self.stride / splits
                && heads <= out.size() / 4 / d,
            "invalid attention partials"
        );
        Ok(())
    }
}

pub fn merge_splits(
    g: &Gpu,
    (partials, at): (Span, Partial),
    gate: Option<Gate>,
    out: Span,
    [splits, heads, d]: [usize; 3],
) -> Result<()> {
    at.check(splits, heads, d, partials, out)?;
    let product = matches!(gate, Some(Gate::Multiply(..)));
    let (gate, stride) = match gate {
        Some(Gate::Multiply(v, stride) | Gate::Divide(v, stride)) => {
            ensure!(
                stride >= d
                    && u32::try_from(stride).is_ok()
                    && v.size() / 4 >= d
                    && heads - 1 <= (v.size() / 4 - d) / stride
            );
            (Some(v), Some(stride))
        }
        None => (None, None),
    };
    let kernel = c"merge_splits";
    #[cfg(feature = "matrix-trial")]
    let kernel = if heads == 32
        && !product
        && at.stride == d + 2
        && at.values == 2
        && at.head == 0
        && stride.is_none_or(|s| s == d)
    {
        g.policy
            .decode
            .merge_kernel(splits, d, g.policy.matrix.rows)
    } else {
        kernel
    };
    launch!(
        g,
        kernel,
        heads,
        d,
        partials,
        ptr(gate),
        out,
        splits as u32,
        d as u32,
        at.stride as u32,
        at.values as u32,
        at.head as u32,
        stride.unwrap_or(0) as u32,
        u32::from(product)
    );
    Ok(())
}

/// `merge_splits` for the partial rows of ops/attention.hip.
pub(super) fn merge(
    g: &Gpu,
    work: Span,
    gate: Option<Span>,
    out: Span,
    splits: usize,
    heads: usize,
    d: usize,
) -> Result<()> {
    let at = Partial {
        stride: d + 2,
        values: 2,
        head: 0,
    };
    let gate = gate.map(|v| Gate::Divide(v, d));
    merge_splits(g, (work, at), gate, out, [splits, heads, d])
}

#[test]
fn merge_layout_limits() {
    let buf = /* SAFETY: layout test only. */ unsafe { Span::from_addr(16, 2 * 3 * 264 * 4) };
    let at = Partial {
        stride: 264,
        values: 0,
        head: 256,
    };
    assert!(at.check(2, 3, 256, buf, buf).is_ok());
    for (splits, heads, width) in [(2, 4, 256), (1, 1, 0), (usize::MAX, 2, 256), (0, 3, 256)] {
        assert!(at.check(splits, heads, width, buf, buf).is_err());
    }
    for bad in [
        Partial { head: 263, ..at },
        Partial {
            values: usize::MAX,
            ..at
        },
        Partial { stride: 0, ..at },
    ] {
        assert!(bad.check(1, 1, 256, buf, buf).is_err());
    }
}
