use super::*;

const COLS: usize = 2048;

fn eligible(n: usize, window: bool, short: bool, count: usize) -> bool {
    (2..=crate::plan::MAX_TILE as usize).contains(&n)
        && !window
        && !(short && n < 128)
        && matches!(count, 2 | 3)
}

pub(super) fn compatible(
    enc: Encoding,
    kernel: Option<BlockKernel>,
    cols: usize,
    rows: usize,
) -> bool {
    enc == Q8_0
        && matches!(kernel, Some(BlockKernel::Quant))
        && cols == COLS
        && matches!(rows, 512 | 8192)
}

// (address, capacity, used bytes). Spare capacity can include router
// scores or a neighbouring projection and is not part of the operand.
fn disjoint(spans: &[(u64, usize, usize)]) -> bool {
    spans
        .iter()
        .enumerate()
        .all(|(i, &(addr, capacity, used))| {
            addr != 0
                && addr.is_multiple_of(16)
                && used <= capacity
                && addr.checked_add(used as u64).is_some_and(|end| {
                    spans[..i]
                        .iter()
                        .all(|&(prev, _, len)| end <= prev || prev + len as u64 <= addr)
                })
        })
}

type Buffer = (u64, usize);

#[derive(Clone, Copy)]
struct Prompt {
    n: usize,
    window: bool,
    short: bool,
    input: Buffer,
    scratch: Buffer,
    /// Bytes the shared pack writes, for Q8_1 or for FP16 rows.
    operand: usize,
}

#[derive(Clone, Copy)]
struct Projection<T> {
    consumer: T,
    enc: Encoding,
    kernel: Option<BlockKernel>,
    cols: usize,
    rows: usize,
    stride: usize,
    weights: Buffer,
    output: Buffer,
}

// Zero means no writes. An error after submission propagates to the caller,
// never back into an independent retry of a partially submitted group.
fn submit<T: Copy, Q>(
    prompt: Prompt,
    projections: impl ExactSizeIterator<Item = Option<Projection<T>>>,
    pack: impl FnOnce() -> Result<Q>,
    mut project: impl FnMut(T, &Q) -> Result<()>,
    independent: impl FnOnce(T) -> Result<()>,
) -> Result<usize> {
    let n = prompt.n;
    let count = projections.len();
    if !eligible(n, prompt.window, prompt.short, count) {
        return Ok(0);
    }
    let region = |(address, size): Buffer, bytes| (address, size, bytes);
    let mut spans = [(0, 0, 0); 8];
    spans[0] = region(prompt.input, n * COLS * 4);
    spans[1] = region(prompt.scratch, prompt.operand);
    let mut consumers = [None; 3];
    let mut shared = 0;
    let mut fallback = None;
    for (i, m) in projections.enumerate() {
        let Some(m) = m else { return Ok(0) };
        if compatible(m.enc, m.kernel, m.cols, m.rows) {
            consumers[shared] = Some(m.consumer);
            shared += 1;
        } else if count == 3
            && fallback.is_none()
            && m.cols == COLS
            && matches!(m.rows, 512 | 8192)
            && match m.kernel {
                Some(BlockKernel::Quant) => m.enc != Q8_0 && !plain(m.enc),
                None => matches!(m.enc, F32 | F16 | BF16 | IQ4_XS | IQ4_NL),
                _ => false,
            }
        {
            fallback = Some(m.consumer);
        } else {
            return Ok(0);
        }
        // Include the independent operand in alias and bounds checks before
        // reordering. Its block size can differ from that of both consumers.
        let (block, bytes) = m.enc.block();
        if m.stride != m.rows * COLS / block * bytes {
            return Ok(0);
        }
        spans[2 + i * 2] = region(m.weights, m.stride);
        spans[3 + i * 2] = region(m.output, n * m.rows * 4);
    }
    if shared < 2 || !disjoint(&spans[..2 + 2 * count]) {
        return Ok(0);
    }
    {
        let packed = pack()?;
        for consumer in consumers.into_iter().flatten() {
            project(consumer, &packed)?;
        }
    }
    // The ordinary projection may overwrite the entire Q8_1 workspace.
    // Submit it only after the ordered stream has all readers of this pack.
    if let Some(consumer) = fallback {
        independent(consumer)?;
    }
    Ok(shared)
}

impl Layer {
    /// One input version, one GPU and its ordered compute stream per call.
    /// Consumers have no independent source, row map, pitch or stream.
    /// Nothing is cached by address. True covers every projection, including
    /// the ordinary call for a third matrix with a different operand.
    pub(in crate::resident) fn try_shared_q8_prompt(
        &self,
        g: &Gpu,
        x: Span,
        n: usize,
        projections: &[(&str, Span)],
    ) -> Result<bool> {
        #[cfg(test)]
        if !g.policy.shared_q8_prompt {
            return Ok(false);
        }
        let Some(q) = g.quant else { return Ok(false) };
        let half = projections
            .iter()
            .filter_map(|(name, _)| self.device.get(*name))
            .filter(|m| compatible(m.enc, m.blocks, m.cols, m.rows))
            .all(|m| m.wide16(g, n));
        let buffer = |s: Span| (u64::from(s), s.size());
        let prompt = Prompt {
            n,
            window: g.window.is_some(),
            short: g.policy.cpu_short_tiles,
            input: buffer(x),
            scratch: buffer(q),
            operand: if half {
                bytes16(n, COLS)
            } else {
                token_bytes(n)
            },
        };
        let group = projections.iter().map(|&(name, y)| {
            let m = self.device.get(name)?;
            if (name.starts_with("hc_") && name.ends_with("_up.weight"))
                || (m.blocks.is_none()
                    && spud_format::capabilities::dense_type(m.enc) != Some(m.kind))
            {
                return None;
            }
            Some(Projection {
                consumer: (name, m, y),
                enc: m.enc,
                kernel: m.blocks,
                cols: m.cols,
                rows: m.rows,
                stride: m.stride,
                weights: buffer(m.data),
                output: buffer(y),
            })
        });
        // Exactly quant_dense's prompt Q8_0 operand: layout 1, one
        // reference scale per 32 values, no routing or pitch padding.
        let mut host_us = 0.;
        let shared = submit(
            prompt,
            group,
            || {
                let start = (g.diagnostics.q8_cost.is_some() || g.diagnostics.profile.is_some())
                    .then(std::time::Instant::now);
                if half {
                    return pack16(g, x, COLS, COLS, n, q);
                }
                let q =
                    pack_reference(g, x, (COLS, COLS), n, dense_layout(Q8_0, false), Q8_0, None)?;
                if let Some(start) = start {
                    host_us = start.elapsed().as_secs_f64() * 1e6;
                }
                Ok(q)
            },
            |(_, m, y), &q| {
                if half {
                    m.product16(g, q, y, n)
                } else {
                    m.mmq(g, q, y, n)
                }
            },
            |(name, _, y)| self.mm(g, name, x, y, n),
        )?;
        // The counters describe Q8_1 packs.
        if shared > 0 && !half {
            dense::record_prompt(g, n, shared, host_us);
        }
        Ok(shared > 0)
    }
}

#[cfg(test)]
mod tests;
