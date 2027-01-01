//! Build and dispatch grouped expert tiles during prefill.
use super::*;

// Split runs by tile width, retaining the sorted pair order for the downstream mix.
// Expert IDs are relative to the currently resident slab.
pub(crate) fn descriptors(
    routes: &[u32],
    first: usize,
    count: usize,
    tokens: usize,
    width: usize,
) -> Result<Vec<u32>> {
    ensure!(
        matches!(width, 16 | 32 | 64) || (cfg!(all(test, feature = "replay")) && width == 128),
        "invalid MMQ width"
    );
    let mut result = routes.to_vec();
    let mut begin = 0;
    for group in routes.chunk_by(|a, b| a & 255 == b & 255) {
        let id = (group[0] & 255) as usize;
        ensure!(
            (first..first + count).contains(&id)
                && group.iter().all(|r| ((*r >> 8) as usize) < tokens),
            "invalid MMQ route"
        );
        for chunk in group.chunks(width) {
            result.extend([(id - first) as u32, begin, chunk.len() as u32]);
            begin += chunk.len() as u32;
        }
    }
    Ok(result)
}

/// Contiguous views into the current tile or its staged metadata.
#[derive(Clone, Copy)]
pub struct Table {
    pub pairs: Span,
    pub tiles: Span,
    // Number of 16- then 32-column descriptors before the wide tiles.
    pub tails: [usize; 2],
}

impl Table {
    pub fn len(self) -> usize {
        self.pairs.size() / 4
    }
}

pub enum Routes<'a> {
    Decode(&'a [u32]),
    Prompt(&'a [u32]),
    Prepared(Table),
}

#[cfg(test)]
pub fn experts(
    g: &Gpu,
    weights: [Span; 3],
    x: Span,
    work: Span,
    out: Span,
    mode: Routes<'_>,
) -> Result<()> {
    experts_for(g, ExpertLayout::REFERENCE, weights, x, work, out, mode)
}
pub fn experts_for(
    g: &Gpu,
    layout: ExpertLayout,
    weights: [Span; 3],
    x: Span,
    work: Span,
    out: Span,
    mode: Routes<'_>,
) -> Result<()> {
    experts_packed(g, layout, weights, (x, None), work, out, mode)
}

/// `experts_for` with the tile's tokens optionally packed by `pack_tokens`.
/// Pairs with a transposed operand then gather their gate and up inputs.
pub fn experts_packed(
    g: &Gpu,
    layout: ExpertLayout,
    weights: [Span; 3],
    (x, packed): (Span, Option<Span>),
    work: Span,
    out: Span,
    mode: Routes<'_>,
) -> Result<()> {
    let decode = matches!(mode, Routes::Decode(_));
    let n = match mode {
        Routes::Decode(routes) | Routes::Prompt(routes) => routes.len(),
        Routes::Prepared(table) => table.len(),
    };
    if n == 0 {
        return Ok(());
    }
    let tokens = x.size() / (2048 * 4);
    let kernels = layout.kernels(g.expert_kernels(tokens))?;
    let strides = [kernels.gate.0, kernels.up.0, kernels.down.0].map(expert_bytes);
    let count = weights[0].size() / strides[0];
    ensure!(
        weights
            .iter()
            .zip(strides)
            .all(|(w, stride)| w.size() == count * stride)
    );
    let gate = work.floats(0, n * 512);
    let up = work.floats(n * 512, n * 512);
    let half = !decode && half_tokens(packed, tokens);
    ensure!(out.size() >= n * 2048 * if half { 2 } else { 4 });
    let mut ids = [0u8; 8];
    let mut tails = [0; 2];
    let (table, tiles, nt) = match mode {
        Routes::Decode(routes) => {
            ensure!(n <= 8 && routes.iter().all(|&id| (id as usize) < count));
            for (dst, &id) in ids.iter_mut().zip(routes) {
                *dst = u8::try_from(id)?;
            }
            (None, 0, n)
        }
        Routes::Prepared(t) => {
            ensure!(t.tiles.size().is_multiple_of(12) && t.tiles.size() > 0 && count > 0);
            tails = t.tails;
            ensure!(tails[0] + tails[1] <= t.tiles.size() / 12);
            (Some(t.pairs), u64::from(t.tiles), t.tiles.size() / 12)
        }
        Routes::Prompt(routes) => {
            let meta = descriptors(routes, 0, count, tokens, kernels.width)?;
            let table = work.floats(n * 1024, meta.len());
            g.upload("routes.h2d", table, &meta)?;
            (
                Some(table),
                u64::from(table.floats(n, meta.len() - n)),
                (meta.len() - n) / 3,
            )
        }
    };
    // `pack_tokens` chose the operand.
    if let (true, Some(src), Some(pairs)) = (half, packed, table) {
        let q = g.quant.context("missing activation workspace")?;
        let tiles = match mode {
            Routes::Prepared(t) => t.tiles,
            _ => pairs.floats(n, nt * 3),
        };
        let [ge, ue, de] = [layout.gate, layout.up, layout.down];
        if ge == ue {
            gate_up16(
                g,
                ge,
                [weights[0], weights[1]],
                src,
                q,
                (n, tokens),
                (tiles, pairs),
            )?;
        } else {
            for (enc, w, y) in [(ge, weights[0], gate), (ue, weights[1], up)] {
                let table = (tiles, Some(pairs));
                expert16(g, enc, w, src, y, [2048, 512], (n, tokens), table)?;
            }
            swiglu16(g, gate, up, n, q)?;
        }
        return expert16(
            g,
            de,
            weights[2],
            q,
            out,
            [512, 2048],
            (n, n),
            (tiles, None),
        );
    }
    // IQ4 keeps the ordinary 64-column descriptors, so fixed stage
    // prefetch still works. The static gate/up kernel accepts both
    // gathered rows and indices into the original packed token tile.
    let adaptive = !decode && (layout.paired_iq4(g, tokens) || layout.adaptive(g, tokens));
    let specialized = adaptive && !g.adaptive_mmq();
    let indexed = if specialized && g.policy.indexed_mmq {
        packed
    } else {
        None
    };
    if let Some(src) = indexed {
        ensure!(src.size() >= token_bytes(tokens) && table.is_some_and(|p| p.size() >= n * 4));
    }
    let project = |w: Span, q: Span, dst: Span, part: usize| {
        let down = part == 2;
        let (k, r) = if down {
            (512usize, 2048usize)
        } else {
            (2048, 512)
        };
        let (enc, mv, mm) = [kernels.gate, kernels.up, kernels.down][part];
        if decode {
            g.grid(
                mv,
                mv.to_str().unwrap(),
                [r / 4, n],
                128,
                &mut [
                    w.into(),
                    q.into(),
                    dst.into(),
                    u32::try_from(k)?.into(),
                    u32::try_from(r)?.into(),
                    crate::resident::gpu::Argument::U64(u64::from_le_bytes(ids)),
                    u32::from(!down).into(),
                ],
            )
        } else {
            let fused = !down && kernels.fused;
            if specialized {
                let direct = !down && indexed.is_some();
                let names = match (enc, direct) {
                    (IQ4_XS, false) => [c"mmq_tile_iq4_64"; 3],
                    (IQ4_XS, true) => [c"mmq_tile_iq4_idx_64"; 3],
                    (Q4_K, false) => [c"mmq_tile_q4_16", c"mmq_tile_q4_32", c"mmq_tile_q4_64"],
                    (Q5_K, false) => [c"mmq_tile_q5_16", c"mmq_tile_q5_32", c"mmq_tile_q5_64"],
                    (Q6_K, false) => [c"mmq_tile_q6_16", c"mmq_tile_q6_32", c"mmq_tile_q6_64"],
                    (Q4_K, true) => [
                        c"mmq_tile_q4_idx_16",
                        c"mmq_tile_q4_idx_32",
                        c"mmq_tile_q4_idx_64",
                    ],
                    (Q5_K, true) => [
                        c"mmq_tile_q5_idx_16",
                        c"mmq_tile_q5_idx_32",
                        c"mmq_tile_q5_idx_64",
                    ],
                    (Q6_K, true) => [
                        c"mmq_tile_q6_idx_16",
                        c"mmq_tile_q6_idx_32",
                        c"mmq_tile_q6_idx_64",
                    ],
                    _ => unreachable!(),
                };
                #[cfg(all(test, feature = "replay"))]
                if g.policy.reuse_mmq {
                    let kernel = match enc {
                        Q4_K => c"mmq_tile_q4_128",
                        Q5_K => c"mmq_tile_q5_128",
                        Q6_K => c"mmq_tile_q6_128",
                        _ => unreachable!(),
                    };
                    return g.grid(
                        kernel,
                        kernel.to_str().unwrap(),
                        [r / 128 * if down { 1 } else { 2 }, nt],
                        256,
                        &mut [
                            w.into(),
                            q.into(),
                            dst.into(),
                            u32::try_from(k)?.into(),
                            u32::try_from(r)?.into(),
                            u32::try_from(n)?.into(),
                            u32::try_from(n + 64)?.into(),
                            crate::resident::gpu::Argument::Buffer(tiles),
                            if down {
                                crate::resident::gpu::Argument::Buffer(0)
                            } else {
                                weights[1].into()
                            },
                            crate::resident::gpu::Argument::Buffer(0),
                        ],
                    );
                }
                let mut offset = 0;
                let lengths = [tails[0], tails[1], nt - tails[0] - tails[1]];
                for (kernel, len) in names.into_iter().zip(lengths) {
                    if len == 0 {
                        continue;
                    }
                    g.grid(
                        kernel,
                        kernel.to_str().unwrap(),
                        [r / 64 * if down { 1 } else { 2 }, len],
                        128,
                        &mut [
                            w.into(),
                            q.into(),
                            dst.into(),
                            u32::try_from(k)?.into(),
                            u32::try_from(r)?.into(),
                            u32::try_from(n)?.into(),
                            u32::try_from(if direct { tokens + 64 } else { n + 64 })?.into(),
                            crate::resident::gpu::Argument::Buffer(tiles + 12 * offset),
                            if down {
                                crate::resident::gpu::Argument::Buffer(0)
                            } else {
                                weights[1].into()
                            },
                            crate::resident::gpu::Argument::Buffer(table.map_or(0, u64::from)),
                        ],
                    )?;
                    offset += len as u64;
                }
                return Ok(());
            }
            if adaptive {
                let kernel = match enc {
                    Q4_K => c"mmq_q4_adaptive",
                    Q5_K => c"mmq_q5_adaptive",
                    Q6_K => c"mmq_q6_adaptive",
                    _ => unreachable!(),
                };
                return g.grid(
                    kernel,
                    kernel.to_str().unwrap(),
                    [r / 64 * if down { 1 } else { 2 }, nt],
                    128,
                    &mut [
                        w.into(),
                        q.into(),
                        dst.into(),
                        u32::try_from(k)?.into(),
                        u32::try_from(r)?.into(),
                        u32::try_from(n)?.into(),
                        u32::try_from(n + 64)?.into(),
                        crate::resident::gpu::Argument::Buffer(tiles),
                        if down {
                            crate::resident::gpu::Argument::Buffer(0)
                        } else {
                            weights[1].into()
                        },
                    ],
                );
            }
            let mut args = [
                w.into(),
                q.into(),
                dst.into(),
                u32::try_from(k)?.into(),
                u32::try_from(r)?.into(),
                u32::try_from(n)?.into(),
                u32::try_from(n + 64)?.into(),
                crate::resident::gpu::Argument::Buffer(tiles),
                weights[0].into(),
            ];
            g.grid(
                mm,
                mm.to_str().unwrap(),
                [
                    r / if dense_layout(enc, false) == 0 {
                        4
                    } else if fused {
                        32
                    } else {
                        64
                    },
                    nt,
                ],
                128,
                &mut args[..8 + usize::from(fused)],
            )
        }
    };
    let layout = |enc| dense_layout(enc, decode);
    #[cfg(all(test, feature = "replay"))]
    let mut clock = g.group_clock(n)?;
    let aligned = !decode && kernels.aligned();
    let operand = |enc| {
        // The tokens were packed for the gate. Another layout starts over.
        if let (Some(packed), Some(pairs)) = (packed, table)
            && layout(enc) != 0
            && layout(enc) == layout(kernels.gate.0)
        {
            gather_tokens(g, packed, tokens, pairs, n)
        } else if aligned {
            pack_reference(g, x, (2048, 2048), n, layout(enc), enc, table)
        } else {
            pack(
                g,
                x,
                2048,
                2048,
                if decode { 1 } else { n },
                layout(enc),
                table,
            )
        }
    };
    let q = match indexed {
        Some(src) => src,
        None => operand(kernels.gate.0)?,
    };
    #[cfg(all(test, feature = "replay"))]
    clock.mark("split.input")?;
    if adaptive {
        project(weights[0], q, gate, 0)?;
    } else if !decode && kernels.fused {
        project(weights[1], q, gate, 0)?;
    } else {
        project(weights[0], q, gate, 0)?;
        let q = if layout(kernels.up.0) == layout(kernels.gate.0) {
            q
        } else {
            operand(kernels.up.0)?
        };
        project(weights[1], q, up, 1)?;
    }
    #[cfg(all(test, feature = "replay"))]
    clock.mark("split.gate_up")?;
    let down_layout = layout(kernels.down.0);
    let q = if decode || !kernels.fused {
        if aligned {
            pack_swiglu(g, gate, up, n, down_layout, kernels.down.0)?
        } else {
            pack_swiglu_q8(g, gate, up, n, down_layout)?
        }
    } else if aligned {
        pack_reference(g, gate, (512, 512), n, down_layout, kernels.down.0, None)?
    } else {
        pack(g, gate, 512, 512, n, down_layout, None)?
    };
    #[cfg(all(test, feature = "replay"))]
    clock.mark("split.activation")?;
    project(weights[2], q, out, 2)?;
    #[cfg(all(test, feature = "replay"))]
    clock.mark("split.down")?;
    Ok(())
}
