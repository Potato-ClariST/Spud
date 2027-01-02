//! Allocate the shared draft workspace and collect target hidden states.
use super::*;
use crate::resident::dflash::Taps;

impl Flash {
    pub fn allocate(
        g: &mut Gpu,
        shape: Geometry,
        w: HashMap<String, Matrix>,
        taps: Vec<usize>,
        mask: u32,
        rows: usize,
    ) -> Result<Self> {
        let Geometry {
            width,
            ff,
            heads,
            kv,
            block,
            vocab,
            ..
        } = shape;
        ensure!(
            matches!(
                (shape.causal, heads, kv),
                (true, 16, 2) | (false, 32 | 24, 8)
            ) && matches!(shape.candidates, 1 | 16 | 32)
                && matches!(shape.conv, 2 | 4)
                && shape.window > 0
                && shape.global.is_none_or(|n| (3..=1048576).contains(&n))
                && block == 16
                && width <= 6656
                && ff <= 19968
                && vocab <= 262144
                && !taps.is_empty()
                && taps.len() <= 5
                && rows >= 3
        );
        // The selector has eight waves. Preserve the two-guess default and
        // keep causal checkpoints on their existing execution path.
        let guesses = if shape.causal {
            2
        } else {
            std::env::var("SPUD_DFLASH_GUESSES")
                .unwrap_or_else(|_| "2".into())
                .parse::<usize>()?
        };
        ensure!(
            (1..=MAX_GUESSES).contains(&guesses),
            "SPUD_DFLASH_GUESSES must be 1..=8"
        );
        // With a wider head, leave 10 MiB for packing. This covers both
        // the 128-row FP16 tap projection and 32 attention partitions.
        let pack_bytes = if guesses > 2 { 10 << 20 } else { 12 << 20 };
        let ring = g.alloc(shape.rings())?;
        let slab = g.alloc(shape.work(rows, taps.len()))?;
        let mut offset = 0;
        let mut take = |n| {
            let s = slab.floats(offset, n);
            offset += n;
            s
        };
        Ok(Self {
            shape,
            guesses,
            prompt_end: 0,
            adaptive: false,
            w,
            mask,
            ring,
            capture: take(shape.capture_rows(rows) * taps.len() * width),
            taps,
            pack: take(pack_bytes / 4),
            x: take(TILE * width),
            norm: take(TILE * width),
            mixed: take(block * width),
            dyns: take(block * width * shape.conv / 8),
            q: take(block * heads * 128),
            k: take(TILE * kv * 128),
            v: take(TILE * kv * 128),
            tmp: take(block * width),
            up: take(block * ff),
            gate: take(block * ff),
            logits: take(guesses * vocab),
            ids: take(block),
        })
    }
    /// Target verification writes tightly packed rows at the front. Draft
    /// proposals read the committed ring, never earlier capture rows.
    pub fn lend_capture(&self, pool: &mut crate::ops::workspace::Pool, rows: usize) {
        let mut span = self.capture;
        pool.protect(
            &mut span,
            self.capture_rows(rows) * self.taps.len() * self.shape.width * 4,
        );
    }
    pub fn taps(&self) -> &[usize] {
        &self.taps
    }
    pub fn capture_rows(&self, rows: usize) -> usize {
        self.shape.capture_rows(rows)
    }
    pub fn capture(&self, g: &Gpu, x: Span, layer: usize, rows: usize) -> Result<()> {
        let n = self.capture_rows(rows);
        let hidden = self.shape.width;
        Taps {
            layers: &self.taps,
            hidden,
        }
        .capture(
            g,
            layer,
            x.floats((rows - n) * hidden, n * hidden),
            self.capture,
            n,
        )
    }
}
