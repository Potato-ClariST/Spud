use super::*;
use crate::resident::gpu::{PageCopy, PageGrid};
impl Runtime {
    // Number VRAM slots first so the existing miss counter also accounts
    // for reads from mapped weights while replacement slots are in flight.
    pub(super) fn loan_views(
        &self,
        meta: Span,
        extra: &[Option<Span>],
        previous: &CacheSlots,
        rows: Span,
    ) -> Result<(Vec<DeviceExperts>, Vec<u8>, Option<PageGrid>)> {
        let mut map = vec![0u8; N];
        let mut bases = vec![0u64; 3 * N];
        let mut moves = Vec::with_capacity(rows.size() / PageCopy::BYTES);
        let mut views = Vec::with_capacity(LAYERS);
        for (i, l) in self.weights.layers.iter().enumerate() {
            let w = l.decode.context("missing device weights")?;
            let mut next = 0;
            let mut host = EXPERTS;
            for id in 0..EXPERTS {
                let physical = l.slots.as_ref().map_or(id, |s| s[id] as usize);
                let dst = extra[i * EXPERTS + id];
                let resident = physical < w.first;
                let row = if resident || dst.is_some() {
                    next += 1;
                    next - 1
                } else {
                    host -= 1;
                    host
                };
                map[i * EXPERTS + id] = u8::try_from(row)?;
                let copy =
                    dst.filter(|slot| previous.get(&u64::from(*slot)) != Some(&(i * EXPERTS + id)));
                let strides = w.layout.strides();
                let originals = std::array::from_fn::<_, 3, _>(|m| {
                    let bytes = strides[m];
                    if resident {
                        w.vram[m].part(physical * bytes, bytes)
                    } else {
                        w.mapped[m].part((physical - w.first) * bytes, bytes)
                    }
                });
                if let Some(slot) = copy {
                    ensure!(!resident);
                    moves.push(PageCopy::checked(slot, &originals)?);
                }
                let mut offset = 0;
                for (m, original) in originals.into_iter().enumerate() {
                    let bytes = original.size();
                    let base = if let Some(slot) = dst {
                        ensure!(
                            u64::from(original).is_multiple_of(16),
                            "unaligned mapped source"
                        );
                        slot.part(offset, bytes)
                    } else {
                        original
                    };
                    bases[(3 * i + m) * EXPERTS + row] = base.into();
                    offset += bytes;
                }
            }
            ensure!(next == host);
            views.push(DeviceExperts {
                first: next,
                slots: meta.part(i * EXPERTS, EXPERTS),
                tables: Some(std::array::from_fn(|m| {
                    meta.part(N + (3 * i + m) * EXPERTS * 8, EXPERTS * 8)
                })),
                ..w
            });
        }
        ensure!(moves.len() * PageCopy::BYTES == rows.size());
        meta.part(0, N).upload(&map)?;
        meta.part(N, 3 * N * 8).upload(&bases)?;
        let fills = (!moves.is_empty())
            .then(|| PageGrid::upload(rows, &moves))
            .transpose()?;
        Ok((views, map, fills))
    }
}
