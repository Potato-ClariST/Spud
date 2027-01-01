use super::*;
use crate::plan::KvRows;
mod store;
pub use store::{Store, visit_committed};
#[derive(Clone, Copy)]
pub struct Cache {
    pub live: Span,
    pub pending: Span,
    pub window: usize,
    pub bytes: usize,
}
impl Cache {
    pub fn allocate(g: &mut Gpu, rows: KvRows) -> Result<Self> {
        ensure!(rows.pending > 0, "missing KV staging rows");
        Ok(Self {
            live: g.alloc(rows.live)?,
            pending: g.alloc(rows.pending)?,
            bytes: rows.bytes,
            window: rows.window,
        })
    }

    /// A ring can wrap while committing. A global region cannot. A split
    /// commit may consume the beginning of the pending tile in another region.
    fn accepts(self, first: usize, rows: usize, skip: usize) -> bool {
        if self.bytes == 0 {
            return false;
        }
        let live = self.live.size() / self.bytes;
        let tile = (self.pending.size() / self.bytes).saturating_sub(skip);
        let limit = if self.window == 0 {
            live
        } else {
            u32::MAX as usize
        };
        self.window <= live && KvRows::fits(first, rows, limit, tile)
    }

    pub fn stage(self, g: &Gpu, k: Span, v: Span, rows: usize) -> Result<()> {
        // Sensitivity probe in the likelihood test only.
        let fp32_codes = cfg!(test) && std::env::var_os("SPUD_PPL_Q8_FP32").is_some();
        let width = self.bytes / 68 * 32;
        store(g, (k, v), self.pending, width, rows, fp32_codes)
    }
}

/// `rows` keys and values of `width` FP32 numbers each as Q8 groups, all keys of
/// a row before its values. `fp32_codes` rounds against the scale before it is
/// stored as FP16.
pub fn store(
    g: &Gpu,
    (k, v): (Span, Span),
    out: Span,
    width: usize,
    rows: usize,
    fp32_codes: bool,
) -> Result<()> {
    ensure!(
        width > 0
            && width.is_multiple_of(32)
            && rows > 0
            && rows <= out.size() / (width / 32 * 68)
            && rows <= k.size().min(v.size()) / 4 / width
    );
    grid!(
        g,
        c"store_kv",
        (width * 2).div_ceil(256),
        rows,
        256,
        k,
        v,
        out,
        width as u32,
        u32::from(fp32_codes)
    );
    Ok(())
}
pub fn descriptors(table: Span, caches: &[Cache]) -> Result<()> {
    let mut words = vec![];
    for c in caches {
        ensure!(u32::try_from(c.bytes).is_ok() && u32::try_from(c.window).is_ok() && c.bytes > 0);
        words.extend([
            u64::from(c.live),
            u64::from(c.pending),
            c.bytes as u64 | ((c.window as u64) << 32),
        ]);
    }
    table.upload(&words)
}
pub fn commit(g: &Gpu, table: Span, caches: &[Cache], first: usize, rows: usize) -> Result<()> {
    ensure!(
        !caches.is_empty()
            && caches.len() <= table.size() / 24
            && caches.iter().all(|c| c.accepts(first, rows, 0))
    );
    let (kernel, threads) = (c"op_commit", 256);
    #[cfg(feature = "matrix-trial")]
    let (kernel, threads) = if g.policy.decode.commit
        && rows == 1
        && caches.iter().all(|c| {
            c.bytes == 544
                && matches!(c.window, 0 | 2048)
                && (u64::from(c.live) | u64::from(c.pending)).is_multiple_of(16)
        }) {
        (c"dec_commit544", 64)
    } else {
        (kernel, threads)
    };
    grid!(
        g,
        kernel,
        rows,
        caches.len(),
        threads,
        table,
        first as u32,
        rows as u32
    );
    Ok(())
}
