//! Draft matrices in their stored encoding. BF16 keeps the FP32 kernels of
//! the original checkpoint. Quantized matrices take Q8_1 activations and the
//! target's kernels, with the packed input in the draft's own workspace.
use super::*;
use crate::resident::weights::Matrix;
use graph::{BLOCK, Options};
use spud_format::{capabilities::dense_type, layout::Encoding};

pub(in crate::resident) struct Weight {
    pub data: Span,
    pub enc: Encoding,
    kind: u32,
    cols: usize,
    rows: usize,
    quant: Option<Matrix>,
}

/// One submission of the draft graph over `n` rows.
#[derive(Clone, Copy)]
pub(super) struct Pass<'a> {
    pub g: &'a Gpu,
    pub opt: Options,
    pub n: usize,
    /// Q8_1 activations. Disjoint from every live buffer of the graph.
    pub pack: Span,
}

/// Packed bytes of `n` rows with the guard rows that prompt tiles may read.
pub(super) const fn pack_bytes(n: usize, cols: usize) -> usize {
    (n + 64) * (cols / 32) * 36
}

impl Weight {
    pub fn new(name: &str, data: Span, enc: Encoding, dims: &[u64]) -> Result<Self> {
        ensure!(enc.bytes(dims)? == data.size() as u64);
        let cols = usize::try_from(dims[0])?;
        let rows = usize::try_from(dims[1..].iter().product::<u64>())?;
        let kind = dense_type(enc).context("unsupported DFlash2 encoding")?;
        let quant = kind > 2 && dims.len() == 2 && cols.is_multiple_of(2048);
        Ok(Self {
            data,
            enc,
            kind,
            cols,
            rows,
            quant: quant.then(|| Matrix::draft(name, data, (enc, kind), [cols, rows])),
        })
    }

    /// Kernel arguments of `dense::load`: type, values and bytes per block.
    pub fn layout(&self) -> [u32; 3] {
        let (block, bytes) = self.enc.block();
        [self.kind, block as u32, bytes as u32]
    }

    pub fn project(&self, pass: &Pass, x: Span, y: Span) -> Result<()> {
        self.check(pass.n, x, y)?;
        if let Some(m) = &self.quant {
            let layout = m.draft_layout(pass.n);
            m.pack_rows(pass.g, x, pass.n, layout, pass.pack)?;
            return m.packed_rows(pass.g, pass.pack, y, pass.n);
        }
        let &Pass { g, opt, n, .. } = pass;
        let (rows, cols) = (self.rows as u32, self.cols as u32);
        if self.enc != Encoding::BF16 {
            grid!(
                g,
                c"dflash_float",
                self.rows / 4,
                n,
                128,
                self.data,
                x,
                y,
                rows,
                cols,
                self.kind
            );
        } else if opt.tile && n <= BLOCK {
            grid!(
                g,
                c"dflash_tile",
                self.rows / 4,
                1,
                128,
                self.data,
                x,
                y,
                rows,
                cols,
                n as u32,
                self.data,
                y
            );
        } else {
            launch!(
                g,
                c"dflash_mv",
                (self.rows / 4) * n.div_ceil(8),
                128,
                self.data,
                x,
                y,
                rows,
                cols,
                n as u32
            );
        }
        Ok(())
    }

    /// Two projections of the same rows, such as K/V or gate/up.
    pub fn pair(&self, other: &Self, pass: &Pass, x: Span, y: [Span; 2]) -> Result<()> {
        self.check(pass.n, x, y[0])?;
        other.check(pass.n, x, y[1])?;
        ensure!((self.cols, self.rows) == (other.cols, other.rows));
        let &Pass { g, opt, n, .. } = pass;
        if let (Some(a), Some(b)) = (&self.quant, &other.quant) {
            let layout = a.draft_layout(n);
            if layout == b.draft_layout(n) {
                a.pack_rows(g, x, n, layout, pass.pack)?;
                a.packed_rows(g, pass.pack, y[0], n)?;
                return b.packed_rows(g, pass.pack, y[1], n);
            }
        }
        let tiled = self.enc == Encoding::BF16 && other.enc == Encoding::BF16;
        if tiled && opt.tile && opt.fuse && n <= BLOCK {
            grid!(
                g,
                c"dflash_tile",
                self.rows / 4,
                2,
                128,
                self.data,
                x,
                y[0],
                self.rows as u32,
                self.cols as u32,
                n as u32,
                other.data,
                y[1]
            );
            return Ok(());
        }
        self.project(pass, x, y[0])?;
        other.project(pass, x, y[1])
    }

    fn check(&self, n: usize, x: Span, y: Span) -> Result<()> {
        ensure!(
            n > 0 && x.size() >= n * self.cols * 4 && y.size() >= n * self.rows * 4,
            "short DFlash2 projection buffer"
        );
        Ok(())
    }
}
