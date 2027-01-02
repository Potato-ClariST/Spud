//! Layer execution and transaction boundaries for direct GGUF transformers.
use super::{
    Gpu, Span,
    sequence::{self, GuardClock, Peaks, guard},
};

use crate::ops::{
    Matrix,
    act::{self, Op},
    attn::Attention,
    embed, kv, linear,
    norm::Norm,
    rope::Rope,
    sample,
};
use crate::plan::{
    tiers::Tile,
    transformer::{rope_kinds, same_rope},
};
use anyhow::{Context, Result, ensure};
use spud_format::ModelSpec;
use spud_reference::WeightSource;
#[cfg(feature = "dflash-eval")]
pub(crate) mod flash;
mod layer;
mod loan;
mod placement;
use placement::Group;
#[cfg(test)]
mod tests;
const HEADROOM: u64 = 2048 << 20;

struct Scratch {
    /// Contiguous transient rows only. Logits and KV descriptors outlive prefill.
    rows: Option<Span>,
    ids: Span,
    x: Span,
    norm: Span,
    tmp: Span,
    q: Span,
    k: Span,
    v: Span,
    gate: Span,
    up: Span,
    partial: Span,
    logits: Span,
    verification_logits: Option<Span>,
    table: Span,
    /// Rotary angles of the current tile, one part per `rope_kinds` entry.
    angles: Span,
}
impl Scratch {
    fn new(g: &mut Gpu, spec: &ModelSpec, tile: Tile, staged: bool) -> Result<Self> {
        let sizes = crate::plan::transformer::buffers(spec, tile)?;
        if staged && sizes[..10].iter().all(|s| s.is_multiple_of(256)) {
            let rows = g.alloc(sizes[..10].iter().sum())?;
            let mut spans = [rows; 13];
            let mut offset = 0;
            for (i, size) in sizes.into_iter().enumerate() {
                spans[i] = if i < 10 {
                    let part = rows.part(offset, size);
                    offset += size;
                    part
                } else {
                    g.alloc(size)?
                };
            }
            let mut work = Self::from_spans(spans);
            work.rows = Some(rows);
            return Ok(work);
        }
        let mut spans = [g.alloc(sizes[0])?; 13];
        for (slot, size) in spans[1..].iter_mut().zip(&sizes[1..]) {
            *slot = g.alloc(*size)?;
        }
        Ok(Self::from_spans(spans))
    }

    fn from_spans(spans: [Span; 13]) -> Self {
        let [
            ids,
            x,
            norm,
            tmp,
            q,
            k,
            v,
            gate,
            up,
            partial,
            logits,
            table,
            angles,
        ] = spans;
        Self {
            rows: None,
            ids,
            x,
            norm,
            tmp,
            q,
            k,
            v,
            gate,
            up,
            partial,
            logits,
            verification_logits: None,
            table,
            angles,
        }
    }
}

pub(crate) struct Runtime {
    #[cfg(feature = "dflash-eval")]
    pub(in crate::resident) flash: Option<flash::Flash>,
    graph: Option<super::gpu::Graph>,
    graph_enabled: bool,
    repack: bool,
    pub graph_steps: usize,
    pub weight_payload: crate::plan::tiers::Bytes,
    uploads: Option<std::cell::RefCell<super::gpu::WeightUploads>>,
    _embedding: Option<super::gpu::HostWeights>,
    globals: Group,
    layers: Vec<Group>,
    cache: kv::Store,
    work: Scratch,
    spec: ModelSpec,
    /// The first layer of every rotary schedule.
    ropes: Vec<usize>,
    pub position: usize,
    pub ctx: usize,
    pub tile: usize,
    checks: GuardClock,
    headroom: u64,
    journal: Vec<u8>,
    pub peaks: Peaks,
    // Fields drop in declaration order. Release DMA owners before spud_close.
    gpu: Gpu,
}

impl Runtime {
    pub(super) fn take_images(&mut self) -> Vec<super::vision::Image> {
        std::mem::take(&mut self.gpu.images)
    }
    pub(super) fn images(
        &mut self,
        projector: Option<&super::vision::Projector>,
        images: Vec<super::vision::Image>,
        cancel: impl FnMut() -> bool,
    ) -> Result<()> {
        self.checks = GuardClock::default();

        let a = &self.work;
        let space = [a.up, a.gate, a.partial, a.x, a.tmp, a.norm, a.q, a.k, a.v];
        sequence::prepare_images(
            &mut self.gpu,
            self.headroom,
            projector,
            images,
            &space,
            cancel,
        )
    }
    pub(crate) fn drain(&mut self) -> Result<()> {
        // WeightUploads also queues its copies on the compute stream.
        let compute = self.gpu.sync_compute();
        let uploads = self
            .uploads
            .as_mut()
            .map_or(Ok(()), |u| u.get_mut().finish());
        compute.and(uploads)
    }

    fn rope(&self, i: usize) -> Rope {
        let r = self.spec.dense_rules.as_ref().unwrap();
        let layer = r.graph.layers[i];
        Rope {
            layer,
            mode: r.positions[i],
            freq: layer.frequencies.then(|| self.globals["rope_freqs"].data),
            scale: 1.,
            norm: None,
            table: None,
        }
    }

    /// Where `forward` keeps the angles of layer `i`.
    fn angles(&self, i: usize, rows: usize) -> Option<Span> {
        let r = self.spec.dense_rules.as_ref().unwrap();
        let slot = self.ropes.iter().position(|&k| same_rope(r, k, i))?;
        let stride = self.work.angles.size() / self.ropes.len();
        let bytes = Rope::table_bytes(r.graph.layers[i], rows);
        Some(self.work.angles.part(slot * stride, bytes))
    }

    pub(in crate::resident) fn tune_scan(
        &self,
        reference: f64,
    ) -> Result<super::bandwidth::scan::Scan> {
        super::bandwidth::scan::device(&self.gpu, self.work.gate, reference)
    }

    pub fn allocated(&self) -> usize {
        self.gpu.bytes
    }
    pub fn checkpoint(&mut self) -> Result<()> {
        self.gpu.sync_compute()?;
        self.cache.visit(self.position, true, |span, range| {
            span.read(&mut self.journal[range])
        })
    }
    pub fn restore(&mut self, position: usize, include_global: bool) -> Result<()> {
        self.gpu.sync_compute()?;
        self.gpu.images.clear();
        ensure!(position <= self.ctx);
        self.cache.visit(position, include_global, |span, range| {
            span.upload(&self.journal[range])
        })?;
        self.position = position;
        Ok(())
    }

    pub fn forward(
        &mut self,
        ids: &[u32],
        logits: bool,
        cancel: impl FnMut() -> bool,
    ) -> Result<()> {
        self.evaluate(ids, logits, &[], cancel).map(drop)
    }
    pub fn verify(
        &mut self,
        ids: &[u32],
        draws: &[sample::Draw],
        cancel: impl FnMut() -> bool,
    ) -> Result<Vec<u32>> {
        self.gpu.verifying = true;
        let result = self.evaluate(ids, false, draws, cancel);
        self.gpu.verifying = false;
        result
    }
    fn evaluate(
        &mut self,
        ids: &[u32],
        logits: bool,
        draws: &[sample::Draw],
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Vec<u32>> {
        let rows = ids.len();
        let verify = !draws.is_empty();
        ensure!(!verify || draws.len() == rows);
        let h = self.spec.hidden_size;
        ensure!(
            crate::plan::KvRows::fits(self.position, rows, self.ctx, self.tile)
                && ids.iter().all(|&id| (id as usize) < self.spec.vocab_size),
            "invalid transformer tile"
        );
        if self.repack && (rows == 1) == self.gpu.packed_iq.is_empty() {
            for group in &self.layers {
                group.repack(&mut self.gpu, rows == 1)?;
            }
        }
        let check = self.checks.due(0, rows, verify);
        let g = &self.gpu;
        let a = &self.work;
        let r = self.spec.dense_rules.as_ref().unwrap();
        a.ids.upload(ids)?;
        let table = self.globals["token_embd"];
        embed::lookup(g, table, a.ids, a.x, rows)?;
        g.inject_projected(self.position, rows, h, a.x)?;
        let norm = Norm {
            eps: r.rms_norm_eps,
            offset: r.norm_offset,
            layer: false,
        };
        if r.normalize_embedding {
            norm.apply(g, h, rows, a.x, None, None, a.x)?;
        }
        if r.graph.embedding_scale != 1. {
            act::apply(g, a.x, h * rows, Op::Scale(r.graph.embedding_scale, None))?;
        }
        for &i in &self.ropes {
            let out = self.angles(i, rows).context("missing rope angles")?;
            self.rope(i).tabulate(g, out, self.position, rows)?;
        }
        // All attention grids have reached their final split count. RoPE
        // tables are refreshed outside capture. Only the layer stack is replayed.
        let eligible = self.graph_enabled && rows == 1 && !verify && self.position >= 2047;
        if eligible && self.graph.is_none() {
            match g.capture(|| {
                for i in 0..self.layers.len() {
                    self.layer(i, 1, false)?;
                }
                Ok(())
            }) {
                Ok(graph) => self.graph = Some(graph),
                Err(e) => {
                    eprintln!("Muse HIP Graph unavailable, using ordinary launches: {e:#}");
                    self.graph_enabled = false;
                }
            }
        }
        if eligible && let Some(graph) = &self.graph {
            if check {
                self.peaks.update(&guard(self.headroom)?);
            }
            ensure!(!cancel(), "cancelled before replay");
            graph.run(g, self.position)?;
            self.graph_steps += 1;
        } else {
            for i in 0..self.layers.len() {
                if i % 8 == 0 {
                    ensure!(!cancel(), "cancelled before KV commit");
                    if rows > 1 && !verify || i == 0 && check {
                        self.peaks.update(&guard(self.headroom)?);
                    }
                }
                #[cfg(feature = "dflash-eval")]
                if let Some(f) = &self.flash {
                    f.capture(g, a.x, i, rows)?;
                }
                self.layer(i, rows, verify)?;
            }
        }
        if logits {
            self.logits(a.x.floats((rows - 1) * h, h), 1, a.logits)?;
        }
        let mut predictions = Vec::new();
        let mut commit = rows;
        if verify {
            // Share the vocabulary weight reads across verified rows. Keep
            // sampling in output order so rejected rows consume no draws.
            let vocab = self.spec.vocab_size;
            if let Some(out) = a.verification_logits {
                self.logits(a.x.floats(0, h * rows), rows, out)?;
                sample::verify(g, out.floats(0, rows * vocab), a.partial, a.ids, draws)?;
            } else {
                for (j, &draw) in draws.iter().enumerate() {
                    self.logits(a.x.floats(j * h, h), 1, a.logits)?;
                    sample::queue(g, a.logits, a.partial, a.ids.floats(j, 1), draw)?;
                }
            }
            predictions.resize(rows, 0u32);
            a.ids.read(&mut predictions)?;
            ensure!(
                predictions
                    .iter()
                    .all(|&id| (id as usize) < self.spec.vocab_size),
                "invalid draft verification"
            );
            commit = super::verified_prefix(ids, &predictions);
            predictions.truncate(commit);
        } else if rows > 1 {
            g.sync_compute()?;
            self.peaks.update(&guard(self.headroom)?);
        }
        ensure!(!cancel(), "cancelled before KV commit");
        #[cfg(feature = "dflash-eval")]
        if let Some(f) = &self.flash {
            f.commit(g, self.position, commit)?;
        }
        self.cache.commit(g, a.table, self.position, commit)?;
        self.position += commit;
        Ok(predictions)
    }
    fn logits(&self, x: Span, rows: usize, out: Span) -> Result<()> {
        let g = &self.gpu;
        let a = &self.work;
        let r = self.spec.dense_rules.as_ref().unwrap();
        let norm = Norm {
            eps: r.rms_norm_eps,
            offset: r.norm_offset,
            layer: false,
        };
        norm.apply(
            g,
            self.spec.hidden_size,
            rows,
            x,
            Some(self.globals["output_norm"].data),
            None,
            a.norm,
        )?;
        let head = if r.graph.tied {
            self.globals["token_embd"]
        } else {
            self.globals["output"]
        };
        let inputs = linear::pack(g, head, a.norm, a.partial, rows)?;
        linear::project(g, head, inputs, out, rows)?;
        act::apply(
            g,
            out,
            rows * head.n,
            Op::LogitSoftcap(r.logit_scale, r.logit_softcap),
        )
    }
}
mod cli;
pub(crate) use cli::decode;
pub(super) use cli::resident;

impl sequence::Device for Runtime {
    fn scores(&self) -> sequence::Scores<'_> {
        sequence::Scores {
            gpu: &self.gpu,
            row: self.work.logits,
            work: self.work.partial,
            id: self.work.ids,
        }
    }
}
