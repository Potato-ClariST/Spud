//! Routed projections use the same validated dispatcher as dense weights.
use super::*;
use crate::plan::tiers::{Experts, LayerTier};
pub struct Router {
    pub experts: usize,
    pub top: usize,
    pub sigmoid: bool,
}
impl Router {
    pub fn route(&self, g: &Gpu, x: Span, rows: usize, ids: Span, weights: Span) -> Result<()> {
        ensure!(
            (1..=65536).contains(&self.experts) && (1..=16.min(self.experts)).contains(&self.top)
        );
        ensure!(
            rows > 0
                && rows <= x.size() / 4 / self.experts
                && rows <= ids.size() / 2 / self.top
                && rows <= weights.size() / 4 / self.top
        );
        launch!(
            g,
            c"op_route",
            rows,
            256,
            x,
            ids,
            weights,
            self.experts as u32,
            self.top as u32,
            self.sigmoid as u32
        );
        Ok(())
    }
}
pub struct ExpertsMatrix<'a> {
    pub tiers: Experts,
    pub shape: Matrix,
    pub mapped: Option<Span>,
    pub pageable: &'a [u8],
    pub stage: Span,
}
impl ExpertsMatrix<'_> {
    pub fn resolve(&self, id: u16) -> Result<Matrix> {
        let m = self.shape;
        let n = m.enc.bytes(&[m.k as u64, m.n as u64])? as usize;
        let i = id as usize;
        let (owner, index) = match self.tiers.tier(id)? {
            LayerTier::Vram => (m.data, i),
            LayerTier::Mapped => (
                self.mapped.context("missing mapped experts")?,
                i - self.tiers.vram_experts,
            ),
            LayerTier::Pageable => {
                let start = (i - self.tiers.vram_experts - self.tiers.mapped_experts)
                    .checked_mul(n)
                    .context("expert offset")?;
                ensure!(
                    start <= self.pageable.len()
                        && n <= self.pageable.len() - start
                        && n <= self.stage.size()
                );
                self.stage.upload(&self.pageable[start..start + n])?;
                (self.stage, 0)
            }
        };
        ensure!(index < owner.size() / n);
        Ok(Matrix {
            data: owner.part(index * n, n),
            ..m
        })
    }
    pub fn project(
        &self,
        g: &Gpu,
        id: u16,
        x: Span,
        work: Span,
        out: Span,
        rows: usize,
    ) -> Result<()> {
        let m = self.resolve(id)?;
        linear::project(g, m, linear::pack(g, m, x, work, rows)?, out, rows)
    }
}

/// Execute selected expert triples in router order. Pageable matrices only
/// occupy their staging span until that projection completes on the stream.
pub struct Bank<'a> {
    pub gate: ExpertsMatrix<'a>,
    pub up: ExpertsMatrix<'a>,
    pub down: ExpertsMatrix<'a>,
    pub gelu: bool,
}
pub struct Scratch {
    pub ids: Span,
    pub weights: Span,
    pub packed: Span,
    pub gate: Span,
    pub up: Span,
    pub branches: Span,
}
impl Bank<'_> {
    pub fn execute(
        &self,
        g: &Gpu,
        router: &Router,
        scores: Span,
        x: Span,
        out: Span,
        w: Scratch,
    ) -> Result<()> {
        let h = self.gate.shape.k;
        let f = self.gate.shape.n;
        let k = router.top;
        ensure!(h > 0 && f > 0 && x.size().is_multiple_of(4 * h));
        let rows = x.size() / 4 / h;
        ensure!(
            self.up.shape.k == h
                && self.up.shape.n == f
                && self.down.shape.k == f
                && self.down.shape.n == h
        );
        for m in [&self.gate, &self.up, &self.down] {
            let t = m.tiers;
            ensure!(t.vram_experts + t.mapped_experts + t.pageable_experts == router.experts);
        }
        ensure!(
            w.gate.size().min(w.up.size()) / 4 >= f
                && out.size() >= x.size()
                && k > 0
                && w.branches.size() / k >= x.size()
        );
        router.route(g, scores, rows, w.ids, w.weights)?;
        let mut ids = vec![0u8; 2 * k * rows];
        w.ids.read(&mut ids)?;
        let mut weights = vec![0f32; k * rows];
        w.weights.read(&mut weights)?;
        ensure!(
            weights.iter().all(|v| v.is_finite()),
            "nonfinite routing scores"
        );
        for (index, &pair) in ids.as_chunks::<2>().0.iter().enumerate() {
            let id = u16::from_le_bytes(pair);
            let token = x.floats(index / k * h, h);
            self.gate.project(g, id, token, w.packed, w.gate, 1)?;
            self.up.project(g, id, token, w.packed, w.up, 1)?;
            let down = self.down.resolve(id)?;
            let a = act::pack(g, down, 1, w.gate, w.up, w.packed, self.gelu)?;
            linear::project(g, down, a, w.branches.floats(index * h, h), 1)?;
        }
        mix::Mix {
            rows: w.branches,
            far: None,
            order: mix::Order::Router { pitch: k },
            weights: (w.weights, k),
            shared: None,
            n: h,
            top: k,
        }
        .run(g, rows, mix::Sink::Rows(out))
    }
}
