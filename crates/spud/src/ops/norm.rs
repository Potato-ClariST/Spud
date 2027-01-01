use super::*;
use linear::Operand;

/// Keep mode and accumulation order together. Weighted residual streams
/// normalize one combined row; interleaved gains repeat every four heads.
#[repr(u32)]
enum Mode {
    Rms = 0,
    Layer = 1,
    GainFirst = 2,
}

struct Rows {
    width: usize,
    stride: usize,
    gain_step: usize,
    eps: f32,
    offset: f32,
    mode: Mode,
}

impl Rows {
    fn fits(&self, rows: usize, bytes: usize, gain: Option<Span>) -> bool {
        let width = self.width;
        if rows == 0
            || width == 0
            || width > u32::MAX as usize
            || bytes / 4 < width
            || self.stride > u32::MAX as usize
            || (rows > 1 && (self.stride < width || rows - 1 > (bytes / 4 - width) / self.stride))
        {
            return false;
        }
        let last = (rows - 1).min(3);
        self.gain_step <= u32::MAX as usize
            && gain.is_none_or(|g| {
                let capacity = g.size() / 4;
                capacity >= width
                    && (last == 0
                        || self.gain_step
                            <= ((capacity - width) / last).min(u32::MAX as usize / last))
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        self,
        g: &Gpu,
        x: Span,
        gain: Option<Span>,
        res: Option<Span>,
        weights: Option<Span>,
        out: Span,
        rows: usize,
    ) -> Result<()> {
        let bytes = if weights.is_some() {
            x.size() / 3
        } else {
            x.size()
        };
        ensure!(
            self.fits(rows, bytes.min(out.size()), gain),
            "invalid normalization rows"
        );
        let k = self.width;
        if matches!(self.mode, Mode::GainFirst) && matches!(k, 2048 | 8192) {
            launch!(
                g,
                c"norm_fp32_fixed",
                rows,
                256,
                x,
                ptr(gain),
                out,
                k as u32,
                self.stride as u32,
                self.gain_step as u32
            );
            return Ok(());
        }
        let kernel = c"norm_rows";
        #[cfg(feature = "matrix-trial")]
        let kernel = if (g.policy.decode.norm || g.policy.matrix.rows)
            && !g.capturing()
            && rows == 1
            && k == 6656
            && weights.is_none()
            && matches!(self.mode, Mode::Rms)
        {
            match (gain, res) {
                (_, None) => c"dec_norm_plain",
                (Some(_), Some(_)) => c"dec_norm_shared",
                _ => kernel,
            }
        } else {
            kernel
        };
        // FP32 total() reduces whole waves. RMSNorm uses 256 threads
        // even for a short row to keep its original summation order.
        let threads = if matches!(self.mode, Mode::GainFirst) {
            k.min(256).next_multiple_of(32)
        } else {
            256
        };
        launch!(
            g,
            kernel,
            rows,
            threads,
            x,
            ptr(gain),
            ptr(res),
            out,
            k as u32,
            self.stride as u32,
            self.gain_step as u32,
            self.eps.to_bits(),
            self.offset.to_bits(),
            self.mode as u32,
            ptr(weights)
        );
        Ok(())
    }
}
/// RMSNorm with FP32 sums and the gain folded into the scale, the arithmetic
/// of Qwen4. Rows of `width` values start `stride` apart and take four gains in
/// turn, `step` apart. A `step` of zero repeats the first.
pub fn fp32(
    g: &Gpu,
    x: Span,
    gain: Span,
    out: Span,
    rows: usize,
    [width, stride, step]: [usize; 3],
) -> Result<()> {
    Rows {
        width,
        stride,
        gain_step: step,
        eps: 1e-6,
        offset: 0.,
        mode: Mode::GainFirst,
    }
    .run(g, x, Some(gain), None, None, out, rows)
}

/// RMSNorm of the weighted sum of three residual streams per row.
#[allow(clippy::too_many_arguments)]
pub fn weighted(
    g: &Gpu,
    streams: Span,
    weights: Span,
    gain: Option<Span>,
    out: Span,
    k: usize,
    rows: usize,
    eps: f32,
) -> Result<()> {
    ensure!(eps.is_finite() && eps > 0. && weights.size() >= 12);
    Rows {
        width: k,
        stride: k,
        gain_step: 0,
        eps,
        offset: 0.,
        mode: Mode::Rms,
    }
    .run(g, streams, gain, None, Some(weights), out, rows)
}

#[derive(Clone, Copy)]
pub struct Norm {
    pub eps: f32,
    pub offset: f32,
    pub layer: bool,
}
impl Norm {
    fn validate(self, k: usize, rows: usize, x: Span, gain: Option<Span>) -> Result<()> {
        ensure!(
            self.eps.is_finite()
                && self.eps > 0.
                && self.offset.is_finite()
                && k > 0
                && rows > 0
                && rows <= x.size() / 4 / k
                && gain.is_none_or(|v| v.size() >= k * 4)
        );
        Ok(())
    }
    /// Preserve the full-precision residual as well as the packed
    /// projection input. Unsupported widths and layouts keep two launches.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_pack(
        self,
        g: &Gpu,
        post: Self,
        _verify: bool,
        m: Matrix,
        rows: usize,
        x: Span,
        residual: Span,
        post_gain: Span,
        gain: Span,
        work: Span,
    ) -> Result<Operand> {
        #[cfg(feature = "matrix-trial")]
        if (g.policy.decode.residual_pack || g.policy.matrix.chain)
            && !_verify
            && g.window.is_none()
            && rows == 1
            && !g.capturing()
            && !self.layer
            && !post.layer
            && self.offset.to_bits() == post.offset.to_bits()
            && matches!(m.k, 2048 | 3072 | 6656)
        {
            let a = linear::view(g, m, work, rows)?;
            if a.layout == 0 && u64::from(a.data).is_multiple_of(4) {
                self.validate(m.k, rows, residual, Some(gain))?;
                post.validate(m.k, rows, x, Some(post_gain))?;
                launch!(
                    g,
                    c"dec_residual_pack",
                    1,
                    256,
                    x,
                    residual,
                    post_gain,
                    gain,
                    a.data,
                    m.k as u32,
                    post.eps.to_bits(),
                    self.eps.to_bits(),
                    self.offset.to_bits()
                );
                return Ok(a);
            }
        }
        post.apply(g, m.k, rows, x, Some(post_gain), Some(residual), residual)?;
        Ok(self.pack(g, m, None, rows, residual, gain, work)?.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        self,
        g: &Gpu,
        k: usize,
        rows: usize,
        x: Span,
        gain: Option<Span>,
        res: Option<Span>,
        out: Span,
    ) -> Result<()> {
        self.validate(k, rows, x, gain)?;
        ensure!(out.size() >= k * rows * 4 && res.is_none_or(|v| v.size() >= k * rows * 4));
        Rows {
            width: k,
            stride: k,
            gain_step: 0,
            eps: self.eps,
            offset: self.offset,
            mode: if self.layer { Mode::Layer } else { Mode::Rms },
        }
        .run(g, x, gain, res, None, out, rows)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn pack(
        self,
        g: &Gpu,
        m: Matrix,
        other: Option<(Matrix, Span)>,
        rows: usize,
        x: Span,
        gain: Span,
        work: Span,
    ) -> Result<(Operand, Operand)> {
        self.validate(m.k, rows, x, Some(gain))?;
        let a = linear::view(g, m, work, rows)?;
        let b = if let Some((n, w)) = other {
            ensure!(m.k == n.k);
            linear::view(g, n, w, rows)?
        } else {
            a
        };
        ensure!(!self.layer);
        if a.layout == linear::HALF {
            ensure!(other.is_none(), "one FP16 operand serves every encoding");
            launch!(
                g,
                c"p16_norm_pack",
                rows,
                256,
                x,
                gain,
                a.data,
                m.k as u32,
                rows as u32,
                self.eps.to_bits(),
                self.offset.to_bits()
            );
            return Ok((a, a));
        }
        ensure!(a.layout <= 2 && (other.is_none() || b.layout == 2));
        let kernel = c"dense_norm_pack";
        #[cfg(feature = "matrix-trial")]
        let kernel = if (g.policy.decode.norm || g.policy.matrix.rows)
            && rows == 1
            && m.k == 6656
            && a.layout == 0
            && other.is_none()
            && !g.capturing()
        {
            c"dec_norm_both"
        } else {
            kernel
        };
        launch!(
            g,
            kernel,
            rows,
            256,
            x,
            gain,
            a.data,
            b.data,
            m.k as u32,
            a.layout,
            (rows + 64) as u32,
            other.is_some() as u32,
            self.eps.to_bits(),
            self.offset.to_bits()
        );
        Ok((a, b))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn apply_bias(
        self,
        g: &Gpu,
        k: usize,
        rows: usize,
        x: Span,
        gain: Option<Span>,
        bias: Option<Span>,
        out: Span,
    ) -> Result<()> {
        self.validate(k, rows, x, gain)?;
        ensure!(out.size() >= k * rows * 4 && bias.is_none_or(|b| b.size() >= k * 4));
        launch!(
            g,
            c"op_layernorm_bias",
            rows,
            256,
            x,
            ptr(gain),
            ptr(bias),
            out,
            k as u32,
            self.eps.to_bits()
        );
        Ok(())
    }
}

#[test]
fn check_strided_gain_groups() {
    let mut r = Rows {
        width: 128,
        stride: 256,
        gain_step: 128,
        eps: 1e-6,
        offset: 0.,
        mode: Mode::GainFirst,
    };
    let g = /* SAFETY: layout test only. */ unsafe { Span::from_addr(16, 4 * 128 * 4) };
    let full = (7 * 256 + 128) * 4;
    assert!(r.fits(8, full, Some(g)));
    assert!(!r.fits(8, full - 1, Some(g)));
    assert!(!r.fits(8, full, Some(g.part(0, g.size() - 1))));
    assert!(!r.fits(usize::MAX, full, None));
    r.gain_step = usize::MAX;
    assert!(!r.fits(8, full, Some(g)));
    r.gain_step = 0;
    r.stride = 0;
    assert!(r.fits(1, full, Some(g)));
    assert!(!r.fits(2, full, Some(g)));
}
