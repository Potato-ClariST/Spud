//! The weighted sum of routed expert rows, for every model with experts.
use super::*;

/// Where the row of each rank lies.
#[derive(Clone, Copy)]
pub enum Order {
    /// The ranks of a token follow each other. Its first row is `pitch` rows
    /// after that of the previous token.
    Router { pitch: usize },
    /// The weights name the row of each rank, as FP32 after the factors.
    Placed,
}

/// Expert rows of `n` values, `top` for each token.
#[derive(Clone, Copy)]
pub struct Mix {
    pub rows: Span,
    /// The rows from this index on are here instead.
    pub far: Option<(usize, Span)>,
    pub order: Order,
    /// Factors by rank, and the values from one token to the next.
    pub weights: (Span, usize),
    /// Shared expert rows, the values between them, and one gate per token.
    pub shared: Option<(Span, usize, Span)>,
    pub n: usize,
    pub top: usize,
}

/// Where the sum of each token goes.
#[derive(Clone, Copy)]
pub enum Sink {
    Rows(Span),
    /// Added to the four residual streams of each token, with four factors per
    /// token, this many values apart.
    Streams(Span, (Span, usize)),
}

impl Mix {
    pub fn run(self, g: &Gpu, tokens: usize, sink: Sink) -> Result<()> {
        let Self { n, top, .. } = self;
        let row = n * 4;
        let (weights, stride) = self.weights;
        let (pitch, placed) = match self.order {
            Order::Router { pitch } => (pitch, false),
            Order::Placed => (0, true),
        };
        let (split, far) = self.far.unwrap_or((u32::MAX as usize, self.rows));
        // One token may leave its last row short of the pitch.
        let span = |stride: usize, len: usize| ((tokens - 1) * stride + len) * 4;
        ensure!(tokens > 0 && n > 0 && top > 0);
        ensure!(weights.size() >= span(stride, if placed { 2 * top } else { top }));
        // The producer of placed rows keeps them inside both buffers.
        let used = if placed {
            0
        } else {
            (tokens - 1) * pitch + top
        };
        ensure!(self.rows.size() >= used.min(split) * row);
        ensure!(self.far.is_none() || far.size() >= used.saturating_sub(split) * row);
        let (shared, shared_stride, gate) = match self.shared {
            Some((rows, stride, gate)) => {
                ensure!(rows.size() >= span(stride, n) && gate.size() >= tokens * 4);
                (rows.into(), stride, gate.into())
            }
            None => (Argument::Buffer(0), 0, Argument::Buffer(0)),
        };
        let (out, streams, code, code_stride) = match sink {
            Sink::Rows(out) => {
                ensure!(out.size() >= tokens * row);
                (out.into(), Argument::Buffer(0), Argument::Buffer(0), 0)
            }
            Sink::Streams(streams, (code, stride)) => {
                ensure!(streams.size() >= tokens * 4 * row && code.size() >= span(stride, 4));
                (Argument::Buffer(0), streams.into(), code.into(), stride)
            }
        };
        grid!(
            g,
            c"mix_experts",
            n.div_ceil(256),
            tokens,
            256,
            self.rows,
            far,
            u32::try_from(split)?,
            u32::try_from(pitch)?,
            u32::from(placed),
            weights,
            u32::try_from(stride)?,
            shared,
            u32::try_from(shared_stride)?,
            gate,
            u32::try_from(n)?,
            u32::try_from(top)?,
            out,
            streams,
            code,
            u32::try_from(code_stride)?
        );
        Ok(())
    }
}
