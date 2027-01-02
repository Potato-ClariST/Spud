//! Muse DFlash2 GGUF. The target commits the verified prefix before its
//! hidden states enter the draft ring. Noise never enters that ring.
//! Equations follow llama.cpp 65c9b1582 src/models/dflash{,2}.cpp.
use super::*;
use crate::resident::auxiliary::Weights;
use crate::resident::dflash::direct::Geometry;
use crate::resident::dflash::direct_gguf::Draft;
use std::path::Path;

const WIDTH: usize = 6656;
const FF: usize = 19968;
const VOCAB: usize = 202048;
const BLOCK: usize = 16;
const WINDOW: usize = 2048;
const LAYERS: usize = 5;
const GEOMETRY: Geometry = Geometry {
    width: WIDTH,
    ff: FF,
    layers: LAYERS,
    vocab: VOCAB,
    heads: 32,
    kv: 8,
    theta: 500000.,
    eps: 1e-5,
    causal: false,
    candidates: 16,
    block: BLOCK,
    conv: 2,
    window: WINDOW,
    global: None,
};
pub(crate) struct Source(Draft);
impl Source {
    pub fn inspect(path: &Path, model: &dyn WeightSource) -> Result<Self> {
        let spec = model.spec();
        ensure!(
            spec.family_id == spud_format::families::muse::ID && spec.num_layers == 52,
            "expected Muse target"
        );
        let tensors = Weights::open(path)?;
        let shape = if tensors
            .meta
            .get("dflash.selector_rank")
            .and_then(|v| v.as_u64())
            == Some(1)
        {
            Geometry {
                ff: 7168,
                candidates: 1,
                ..GEOMETRY
            }
        } else {
            GEOMETRY
        };
        Ok(Self(Draft::inspect(
            tensors,
            model,
            shape,
            WINDOW,
            &[2, 14, 26, 38, 50],
            201818,
        )?))
    }
    pub fn configure(&self, limits: &mut crate::plan::Limits) -> Result<()> {
        ensure!(
            !limits.lookup() && limits.mmproj.is_none(),
            "Muse DFlash2 needs a text target without prompt lookup"
        );
        ensure!(
            limits.prefill_chunk >= 3,
            "the Muse draft needs at least three rows"
        );
        limits.draft_gpu = self.0.bytes as u64;
        Ok(())
    }
}

pub(super) use crate::resident::dflash::direct::Flash;
impl Runtime {
    pub(in crate::resident) fn install(&mut self, src: Source) -> Result<()> {
        ensure!(
            self.tile >= 3,
            "Muse draft requires at least three verification rows"
        );
        let g = &mut self.gpu;
        let bytes = src.0.bytes;
        let flash = src.0.load(g)?;
        self.peaks.update(&guard(self.headroom)?);
        eprintln!(
            "Muse DFlash2 taps {:?}, {} GPU bytes, {} total",
            flash.taps(),
            bytes,
            g.bytes
        );
        self.flash = Some(flash);
        Ok(())
    }
    /// Compact scratch reserves a full set of attention partitions per
    /// verification row. The normal prompt allocation can have fewer.
    pub(in crate::resident) fn verification_width(&self, guesses: usize) -> usize {
        let cap = if self.work.verification_logits.is_some() {
            self.tile
        } else {
            (self.tile / 128).max(3)
        };
        (guesses + 1).min(cap)
    }

    pub(in crate::resident) fn propose(
        &self,
        anchor: u32,
        masks: usize,
        compact: bool,
    ) -> Result<Vec<u32>> {
        let f = self.flash.as_ref().context("no draft")?;
        let head = if self.spec.dense_rules.as_ref().unwrap().graph.tied {
            self.globals["token_embd"]
        } else {
            self.globals["output"]
        };
        f.propose(
            &self.gpu,
            self.globals["token_embd"],
            head,
            self.position,
            anchor,
            (masks, compact),
        )
    }
}
