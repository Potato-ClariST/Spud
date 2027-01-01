//! RadixArk Qwen4 DFlash2, block width eight. Follow Basalt 2f0ccd71's
//! qwen4exp/decode/dflash2.cpp for context projection and block ordering.
//! Only target-confirmed features enter the rolling context. The block's
//! own keys and values live entirely in scratch.
use super::{
    linear::{Pass, Weight, pack_bytes},
    *,
};
use spud_format::{capabilities::dense_type, layout::Encoding};

const LAYERS: usize = 5;
const WIDTH: usize = 2048;
const KV: usize = 256;
const FF: usize = 6144;
pub(super) const BLOCK: usize = 8;
const MASKS: usize = BLOCK - 1;
const RING_BYTES: usize = super::HISTORY * 2 * KV * 4;
pub(super) const CACHE_BYTES: usize = LAYERS * RING_BYTES;
pub(super) const WORK_BYTES: usize = 8 << 20;
// Live values of one proposal and of one context tile. The rest of the
// workspace holds the Q8_1 rows of a quantized projection.
const TILE: usize = 128;
const PROPOSAL: usize =
    BLOCK * (4 * WIDTH + 512 + 2 * KV + 2 * FF) + MASKS * (VOCAB as usize + 128 * 16 * 2 + 256 + 1);
const CONTEXT: usize = TILE * (WIDTH + 2 * KV);
const _: () = assert!(PROPOSAL.next_multiple_of(4) * 4 + pack_bytes(BLOCK, FF) <= WORK_BYTES);
const _: () = assert!(CONTEXT * 4 + pack_bytes(TILE, LAYERS * WIDTH) <= WORK_BYTES);

struct Conv {
    norm: Span,
    kernel: Weight,
    base: Span,
}

struct Decoder {
    attention: Conv,
    mlp: Conv,
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    q_norm: Span,
    k_norm: Span,
    gate: Weight,
    up: Weight,
    down: Weight,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Options {
    pub tile: bool,
    pub fuse: bool,
    pub split: bool,
    pub trim: bool,
}

impl Options {
    pub(super) const ALL: Self = Self {
        tile: true,
        fuse: true,
        split: true,
        trim: true,
    };
}

pub(super) struct Graph {
    pub(super) options: Options,
    layers: [Decoder; LAYERS],
    fc: Weight,
    hidden_norm: Span,
    norm: Span,
    selector: Weight,
    predecessor: Weight,
    successor: Weight,
    work: Span,
    cache: Span,
}

impl Conv {
    fn input(&self, pass: &Pass, x: Span, tmp: Span, [dynamic, mixed]: [Span; 2]) -> Result<()> {
        let &Pass { g, n, .. } = pass;
        launch!(g, c"dflash_rms", n, 256, x, self.norm, tmp);
        self.kernel.project(pass, tmp, dynamic)?;
        launch!(
            g,
            c"dflash_conv",
            n * 8,
            256,
            tmp,
            self.base,
            dynamic,
            mixed,
            0u32
        );
        Ok(())
    }

    fn residual(&self, pass: &Pass, x: Span, tmp: Span, [dynamic, mixed]: [Span; 2]) -> Result<()> {
        let &Pass { g, opt, n, .. } = pass;
        // Reuse the second half of the projection of this sublayer's input.
        launch!(
            g,
            c"dflash_conv",
            n * 8,
            256,
            tmp,
            self.base,
            dynamic,
            if opt.fuse { x } else { mixed },
            if opt.fuse { 2u32 } else { 1u32 }
        );
        if !opt.fuse {
            launch!(g, c"dflash_add", n * 8, 256, x, mixed);
        }
        Ok(())
    }
}

impl Decoder {
    fn kv(&self, pass: &Pass, x: Span, [k, v]: [Span; 2], pos: usize) -> Result<()> {
        let &Pass { g, n, .. } = pass;
        self.k.pair(&self.v, pass, x, [k, v])?;
        launch!(
            g,
            c"dflash_rope",
            n * 2,
            128,
            k,
            self.k_norm,
            2u32,
            pos as u32
        );
        Ok(())
    }
}

/// The anchor's target embedding, then one mask row per proposal.
pub(super) fn embed(
    g: &Gpu,
    table: Span,
    enc: Encoding,
    out: Span,
    anchor: u32,
    n: usize,
) -> Result<()> {
    let kind = dense_type(enc).context("unsupported DFlash2 embedding")?;
    let (block, bytes) = enc.block();
    launch!(
        g,
        c"dflash_embed",
        n * 8,
        256,
        table,
        out,
        anchor,
        kind,
        block as u32,
        bytes as u32
    );
    Ok(())
}

pub(super) fn select(
    g: &Gpu,
    [pred, succ]: [&Weight; 2],
    partial: Span,
    hidden: Span,
    ids: Span,
    anchor: u32,
    n: usize,
) -> Result<()> {
    if pred.enc == Encoding::BF16 && succ.enc == Encoding::BF16 {
        return super::select_bf16(g, [pred.data, succ.data], partial, hidden, ids, anchor, n);
    }
    let ([a, b, c], [d, e, f]) = (pred.layout(), succ.layout());
    launch!(
        g,
        c"dflash_select_any",
        1,
        256,
        partial,
        hidden,
        pred.data,
        succ.data,
        ids,
        anchor,
        n as u32,
        VOCAB as u32,
        a,
        b,
        c,
        d,
        e,
        f
    );
    Ok(())
}

impl Graph {
    #[cfg(test)]
    pub(super) fn hidden_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = vec![0; BLOCK * WIDTH * 4];
        self.work.floats(0, BLOCK * WIDTH).read(&mut bytes)?;
        Ok(bytes)
    }
    // Weight names, shapes, data ranges and alignment have already been
    // checked by the loader. Resolve them once, outside the token loop.
    pub(super) fn new(
        mut weights: std::collections::HashMap<String, Weight>,
        work: Span,
        cache: Span,
    ) -> Self {
        assert!(work.size() >= WORK_BYTES && cache.size() == CACHE_BYTES);
        assert!(u64::from(work).is_multiple_of(16) && u64::from(cache).is_multiple_of(16));
        let layers = std::array::from_fn(|i| {
            let mut take = |suffix: &str| {
                let name = format!("layers.{i}.{suffix}");
                weights.remove(&name).expect("complete DFlash2 weights")
            };
            Decoder {
                attention: Conv {
                    norm: take("input_layernorm.weight").data,
                    kernel: take("attention_conv.kernel_projection.weight"),
                    base: take("attention_conv.base_kernel").data,
                },
                mlp: Conv {
                    norm: take("post_attention_layernorm.weight").data,
                    kernel: take("mlp_conv.kernel_projection.weight"),
                    base: take("mlp_conv.base_kernel").data,
                },
                q: take("self_attn.q_proj.weight"),
                k: take("self_attn.k_proj.weight"),
                v: take("self_attn.v_proj.weight"),
                o: take("self_attn.o_proj.weight"),
                q_norm: take("self_attn.q_norm.weight").data,
                k_norm: take("self_attn.k_norm.weight").data,
                gate: take("mlp.gate_proj.weight"),
                up: take("mlp.up_proj.weight"),
                down: take("mlp.down_proj.weight"),
            }
        });
        let mut take = |name: &str| weights.remove(name).expect("complete DFlash2 weights");
        Self {
            options: Options::ALL,
            layers,
            fc: take("fc.weight"),
            hidden_norm: take("hidden_norm.weight").data,
            norm: take("norm.weight").data,
            selector: take("candidate_selector.hidden_projection.weight"),
            predecessor: take("candidate_selector.predecessor_codebook"),
            successor: take("candidate_selector.successor_codebook"),
            work,
            cache,
        }
    }

    fn ring(&self, layer: usize) -> Span {
        self.cache.part(layer * RING_BYTES, RING_BYTES)
    }

    pub(super) fn commit(&self, g: &Gpu, taps: Span, pos: usize, n: usize) -> Result<()> {
        ensure!(
            (1..=TILE).contains(&n) && pos <= 1048576 - n && u64::from(taps).is_multiple_of(16)
        );
        let x = self.work.floats(0, n * WIDTH);
        let k = self.work.floats(n * WIDTH, n * KV);
        let v = self.work.floats(n * (WIDTH + KV), n * KV);
        let start = n * (WIDTH + 2 * KV) * 4;
        let pass = &Pass {
            g,
            opt: self.options,
            n,
            pack: self.work.part(start, WORK_BYTES - start),
        };
        self.fc.project(pass, taps, x)?;
        launch!(g, c"dflash_rms", n, 256, x, self.hidden_norm, x);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.kv(pass, x, [k, v], pos)?;
            launch!(g, c"dflash_commit", n, 256, k, v, self.ring(i), pos as u32);
        }
        Ok(())
    }

    pub(super) fn propose(
        &self,
        g: &Gpu,
        global: &Layer,
        pos: usize,
        anchor: u32,
        compact: bool,
        n: usize,
    ) -> Result<[u32; MASKS]> {
        ensure!(pos <= 1048576 - BLOCK && u64::from(anchor) < VOCAB && g.window.is_none());
        ensure!((2..=BLOCK).contains(&n));
        let masks = n - 1;
        let opt = self.options;
        let mut offset = 0;
        let mut take = |count| {
            let span = self.work.floats(offset, count);
            offset += count;
            span
        };
        let x = take(BLOCK * WIDTH);
        let tmp = take(BLOCK * WIDTH);
        let mixed = take(BLOCK * WIDTH);
        let dynamic = take(BLOCK * 512);
        let q = take(BLOCK * WIDTH);
        let k = take(BLOCK * KV);
        let v = take(BLOCK * KV);
        let gate = take(BLOCK * FF);
        let up = take(BLOCK * FF);
        let logits = take(MASKS * VOCAB as usize);
        let partial = take(MASKS * 128 * 16 * 2);
        let selector = take(MASKS * 256);
        let ids = take(MASKS);
        debug_assert_eq!(offset, PROPOSAL);
        let start = PROPOSAL.next_multiple_of(4) * 4;
        let pass = &Pass {
            g,
            opt,
            n,
            pack: self.work.part(start, WORK_BYTES - start),
        };

        let table = global.get("token_embd.weight");
        embed(g, table, global.encoding("token_embd.weight"), x, anchor, n)?;
        #[cfg(test)]
        let dump = std::env::var_os("SPUD_DFLASH_DUMP")
            .map(std::path::PathBuf::from)
            .filter(|p| !compact && !p.join("metadata.json").exists());
        #[cfg(test)]
        if let Some(dir) = &dump {
            write_dump(dir, "cache.f32", self.cache)?;
            write_dump(dir, "embeddings.f32", x)?;
        }

        for (i, layer) in self.layers.iter().enumerate() {
            layer.attention.input(pass, x, tmp, [dynamic, mixed])?;
            layer.q.project(pass, mixed, q)?;
            launch!(
                g,
                c"dflash_rope",
                n * 16,
                128,
                q,
                layer.q_norm,
                16u32,
                pos as u32
            );
            layer.kv(pass, mixed, [k, v], pos)?;
            super::causal_attention(g, [q, k, v], self.ring(i), tmp, logits, pos, n, opt.split)?;
            layer.o.project(pass, tmp, mixed)?;
            layer.attention.residual(pass, x, mixed, [dynamic, tmp])?;

            layer.mlp.input(pass, x, tmp, [dynamic, mixed])?;
            layer.gate.pair(&layer.up, pass, mixed, [gate, up])?;
            launch!(g, c"dflash_swiglu", n * 24, 256, gate, up);
            layer.down.project(pass, gate, tmp)?;
            layer.mlp.residual(pass, x, tmp, [dynamic, mixed])?;
        }
        launch!(g, c"dflash_rms", n, 256, x, self.norm, x);
        let candidates = x.floats(WIDTH, masks * WIDTH);
        let vocab = if compact { PREFIX } else { VOCAB as usize };
        // Keep global token IDs in the selector, without a gather or a
        // second copy of the head. The verifier never uses this bound.
        if compact || masks == 1 {
            global.draft_prefix(g, candidates, logits, masks, vocab)?;
        } else {
            global.mm(g, "output.weight", candidates, logits, masks)?;
        }
        self.selector
            .project(&Pass { n: masks, ..*pass }, candidates, selector)?;
        launch!(
            g,
            c"dflash_top16",
            masks * 128,
            256,
            logits,
            partial,
            vocab as u32
        );
        let codebooks = [&self.predecessor, &self.successor];
        select(g, codebooks, partial, selector, ids, anchor, masks)?;
        let mut out = [0u32; MASKS];
        g.download("dflash.d2h", ids, &mut out[..masks])?;
        ensure!(
            out.iter().all(|&id| u64::from(id) < VOCAB),
            "invalid DFlash2 prediction"
        );
        #[cfg(test)]
        if let Some(dir) = &dump {
            write_dump(dir, "hidden.f32", x)?;
            write_dump(dir, "logits.f32", logits)?;
            write_dump(dir, "selector.f32", selector)?;
            write_dump(dir, "ids.u32", ids)?;
            let info = serde_json::json!({"pos": pos, "anchor": anchor});
            std::fs::write(dir.join("metadata.json"), info.to_string())?;
        }
        Ok(out)
    }
}

#[cfg(test)]
fn write_dump(dir: &std::path::Path, name: &str, src: Span) -> Result<()> {
    let mut bytes = vec![0u8; src.size()];
    src.read(&mut bytes)?;
    std::fs::write(dir.join(name), bytes)?;
    Ok(())
}
