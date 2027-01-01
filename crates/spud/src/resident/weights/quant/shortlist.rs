use super::*;
// Ordinary uses Strata 53f58154 q4_mtp.cu BPE ranges (MIT). All three
// proposal heads index the original output rows in increasing token order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum Shortlist {
    Ordinary,
    Hk,
    Hybrid,
}

impl Shortlist {
    // (first ID, count). An empty final segment puts the last cut at
    // the end of the logits and never launches a projection.
    pub(in crate::resident) fn ranges(self) -> [(usize, usize); 4] {
        match self {
            Self::Ordinary => [(0, 49152), (151640, 40), (248040, 280), (248320, 0)],
            Self::Hk => [(0, 16384), (94208, 32768), (151640, 40), (248040, 280)],
            Self::Hybrid => [(0, 49152), (94208, 57472), (248040, 280), (248320, 0)],
        }
    }

    pub(in crate::resident) fn contains(self, id: u32) -> bool {
        self.ranges()
            .iter()
            .any(|&(start, len)| (start..start + len).contains(&(id as usize)))
    }
}

pub(super) fn shortlist_argmax(g: &Gpu, logits: Span, dst: Span, list: Shortlist) -> Result<()> {
    let [(_, first), (b1, second), (b2, third), (b3, fourth)] = list.ranges();
    let count = first + second + third + fourth;
    ensure!(
        dst.size() >= 4
            && logits.size() >= count * 4
            && count.is_multiple_of(4)
            && u64::from(logits).is_multiple_of(16)
    );
    g.launch(
        c"shortlist_argmax",
        1,
        1024,
        &mut [
            logits.into(),
            u32::try_from(count / 4)?.into(),
            dst.into(),
            u32::try_from(first)?.into(),
            u32::try_from(b1)?.into(),
            u32::try_from(first + second)?.into(),
            u32::try_from(b2)?.into(),
            u32::try_from(first + second + third)?.into(),
            u32::try_from(b3)?.into(),
        ],
    )
}

impl Matrix {
    /// A range of output rows for `n` FP32 inputs, without quantizing them.
    fn plain_rows(
        &self,
        g: &Gpu,
        x: Span,
        y: Span,
        n: usize,
        rows: std::ops::Range<usize>,
    ) -> Result<()> {
        ensure!(self.blocks.is_none() && rows.end <= self.rows && rows.len().is_multiple_of(4));
        let (elements, bytes) = self.enc.block();
        let pitch = self.enc.bytes(&[self.cols as u64])? as usize;
        g.grid(
            c"project_tile",
            &self.label,
            [rows.len() / 4, n.div_ceil(4)],
            128,
            &mut [
                self.data
                    .part(rows.start * pitch, rows.len() * pitch)
                    .into(),
                x.into(),
                y.into(),
                u32::try_from(rows.len())?.into(),
                u32::try_from(self.cols)?.into(),
                self.kind.into(),
                u32::try_from(elements)?.into(),
                u32::try_from(bytes)?.into(),
                u32::try_from(n)?.into(),
                u32::try_from(self.cols)?.into(),
            ],
        )
    }
}

impl Layer {
    pub(in crate::resident) fn indexed_draft_head(&self) -> bool {
        let head = &self.device["output.weight"];
        matches!(head.blocks, Some(BlockKernel::Quant))
            && (head.enc, head.cols, head.rows) == (Q6_K, 2048, 248320)
    }

    pub(in crate::resident) fn draft_indexed(
        &self,
        g: &Gpu,
        x: Span,
        logits: Span,
        dst: Span,
        (prefix, extra): (usize, Span),
    ) -> Result<()> {
        let head = &self.device["output.weight"];
        ensure!(
            prefix > 0
                && prefix.is_multiple_of(4)
                && prefix <= Shortlist::Ordinary.ranges()[1].0
                && (16..=16384).contains(&extra.size())
        );
        let rows = prefix + extra.size() / 4;
        ensure!(
            self.indexed_draft_head()
                && extra.size().is_multiple_of(16)
                && rows <= head.rows
                && logits.size() >= rows * 4
                && u64::from(logits).is_multiple_of(16)
                && matches!(dst.size(), 4 | 12)
        );
        let q = head.dense_input(g, x, 2048, 1, 0)?;
        let prefix = u32::try_from(prefix)?;
        launch!(
            g,
            c"draft_q6_rows",
            rows / 4,
            128,
            head.data,
            q,
            logits,
            prefix,
            extra
        );
        launch!(
            g,
            if dst.size() == 12 {
                c"draft_q6_margin"
            } else {
                c"draft_q6_best"
            },
            1,
            1024,
            logits,
            u32::try_from(rows / 4)?,
            dst,
            prefix,
            extra
        );
        Ok(())
    }

    #[cfg(feature = "dflash-eval")]
    pub(in crate::resident) fn draft_prefix(
        &self,
        g: &Gpu,
        x: Span,
        y: Span,
        n: usize,
        rows: usize,
    ) -> Result<()> {
        let head = &self.device["output.weight"];
        ensure!(
            head.cols == 2048
                && head.rows == 248320
                && rows > 0
                && rows <= head.rows
                && rows.is_multiple_of(128)
                && (1..=8).contains(&n)
                && x.size() >= 4 * n * head.cols
                && y.size() >= 4 * n * rows
                && g.window.is_none()
        );
        if !matches!(head.blocks, Some(BlockKernel::Quant)) {
            return head.plain_rows(g, x, y, n, 0..rows);
        }
        let q = head.dense_input(g, x, head.cols, n, dense_layout(head.enc, false))?;
        head.mmq_rows(g, q, y, n, rows)
    }

    pub(in crate::resident) fn draft_best(
        &self,
        g: &Gpu,
        x: Span,
        logits: Span,
        dst: Span,
        list: Shortlist,
    ) -> Result<()> {
        let head = &self.device["output.weight"];
        ensure!(head.cols == 2048 && head.rows == 248320);
        let mut count = 0;
        if !matches!(head.blocks, Some(BlockKernel::Quant)) {
            for (base, len) in list.ranges() {
                if len > 0 {
                    head.plain_rows(g, x, logits.floats(count, len), 1, base..base + len)?;
                    count += len;
                }
            }
            return shortlist_argmax(g, logits, dst, list);
        }
        let pitch = head.enc.bytes(&[head.cols as u64])? as usize;
        let q = head.dense_input(g, x, 2048, 1, 0)?;
        for (base, len) in list.ranges() {
            if len == 0 {
                break;
            }
            let w = head.data.part(base * pitch, len * pitch);
            g.launch(
                vector_kernel(head.enc)?,
                len / 4,
                128,
                &mut [
                    w.into(),
                    q.into(),
                    logits.floats(count, len).into(),
                    2048u32.into(),
                    u32::try_from(len)?.into(),
                    crate::resident::gpu::Argument::U64(0),
                    0u32.into(),
                ],
            )?;
            count += len;
        }
        shortlist_argmax(g, logits, dst, list)
    }
}
