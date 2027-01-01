//! Token rows of any encoding, for every model.
use super::*;

/// Token IDs known to the host, or a row of them on the device.
#[derive(Clone, Copy)]
pub enum Tokens {
    One(u32),
    Inline([u32; 4], usize),
    Rows(Span, usize),
}

impl Tokens {
    /// Carry short host windows in the launch arguments, without fencing
    /// the compute stream for a separate synchronous token upload.
    pub fn inline(ids: &[u32]) -> Result<Self> {
        ensure!((1..=4).contains(&ids.len()));
        let mut values = [0; 4];
        values[..ids.len()].copy_from_slice(ids);
        Ok(Self::Inline(values, ids.len()))
    }
}

pub fn lookup(g: &Gpu, m: Matrix, ids: Span, out: Span, rows: usize) -> Result<()> {
    copies(g, m, Tokens::Rows(ids, rows), u32::MAX, out, 1)
}

/// Every row `copies` times in a row. `pending` replaces an ID of `!0`, which
/// a draft gives before the host has checked its logits. IDs outside the table
/// give NaN.
pub fn copies(
    g: &Gpu,
    m: Matrix,
    tokens: Tokens,
    pending: u32,
    out: Span,
    copies: usize,
) -> Result<()> {
    let kind = m.kind()?;
    let (ids, values, rows) = match tokens {
        Tokens::One(id) => (Argument::Buffer(0), [id, 0, 0, 0], 1),
        Tokens::Inline(values, n) => {
            ensure!(n <= values.len());
            (Argument::Buffer(0), values, n)
        }
        Tokens::Rows(ids, n) => {
            ensure!(n <= ids.size() / 4, "short token row");
            (ids.into(), [pending, 0, 0, 0], n)
        }
    };
    ensure!(m.k > 0 && m.k.is_multiple_of(m.enc.block().0));
    ensure!(rows > 0 && copies > 0 && rows <= out.size() / 4 / m.k / copies);
    let (block, size) = m.enc.block();
    grid!(
        g,
        c"embed_rows",
        m.k.div_ceil(256),
        rows,
        256,
        m.data,
        ids,
        values[0],
        out,
        kind,
        m.k as u32,
        m.n as u32,
        block as u32,
        size as u32,
        copies as u32,
        values[1],
        values[2],
        values[3]
    );
    Ok(())
}
