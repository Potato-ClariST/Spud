//! Pages shared by prompt replicas and asynchronous expert refresh.
use super::*;

/// One fill_loan descriptor in routed.hip. Each nonempty source contributes
/// whole pages to the same destination, in the order supplied.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(in crate::resident) struct PageCopy(pub(super) [u64; 5]);
impl Plain for PageCopy {}

impl PageCopy {
    pub const BYTES: usize = size_of::<Self>();
    const PAGE: usize = 4096;
    const LIMIT: usize = 1 << 20;

    pub fn checked(dst: Span, sources: &[Span]) -> Result<Self> {
        ensure!(
            (1..=3).contains(&sources.len()),
            "invalid page source count"
        );
        let mut row = [0u64; 5];
        row[0] = dst.into();
        ensure!(
            row[0] != 0 && row[0].is_multiple_of(16),
            "invalid page destination"
        );
        let mut bytes = 0;
        for (i, &src) in sources.iter().enumerate() {
            let addr = u64::from(src);
            let pages = src.size() / Self::PAGE;
            ensure!(
                addr != 0
                    && addr.is_multiple_of(16)
                    && addr.checked_add(src.size() as u64).is_some()
                    && src.size().is_multiple_of(Self::PAGE)
                    && (1..Self::LIMIT).contains(&pages),
                "invalid page source"
            );
            row[1 + i] = addr;
            row[4] |= (pages as u64) << (20 * i);
            bytes += src.size();
        }
        ensure!(bytes <= dst.size(), "page destination too small");
        let end = row[0]
            .checked_add(bytes as u64)
            .context("page destination overflow")?;
        for &src in sources {
            let addr = u64::from(src);
            ensure!(
                end <= addr || addr + src.size() as u64 <= row[0],
                "overlapping page copy"
            );
        }
        Ok(Self(row))
    }

    fn pages(self) -> usize {
        let packed = self.0[4] as usize;
        [0, 20, 40]
            .into_iter()
            .map(|shift| (packed >> shift) & (Self::LIMIT - 1))
            .sum()
    }
}

/// Keep the exact uploaded row count and maximum page extent together for
/// compute, captured compute and asynchronous refresh launches.
pub(in crate::resident) struct PageGrid {
    list: Span,
    dims: [usize; 2],
}
impl PageGrid {
    pub(super) fn dimensions(list: Span, copies: &[PageCopy]) -> Result<[usize; 2]> {
        let addr = u64::from(list);
        ensure!(
            addr != 0
                && addr.is_multiple_of(8)
                && !copies.is_empty()
                && copies.len() <= list.size() / PageCopy::BYTES
                && addr.checked_add(size_of_val(copies) as u64).is_some(),
            "invalid page copy list"
        );
        let pages = copies.iter().map(|copy| copy.pages()).max().unwrap();
        let dims = [pages, copies.len()];
        grid_dimensions(dims)?;
        Ok(dims)
    }

    pub fn upload(list: Span, copies: &[PageCopy]) -> Result<Self> {
        let dims = Self::dimensions(list, copies)?;
        list.upload(copies)?;
        Ok(Self { list, dims })
    }

    pub fn launch(self, g: &Gpu) -> Result<()> {
        self.launch_on(g, g.capture.get())
    }

    pub(super) fn launch_on(self, g: &Gpu, stream: Handle) -> Result<()> {
        g.grid_on(
            stream,
            c"fill_loan",
            "fill_loan",
            self.dims,
            256,
            &mut [self.list.into()],
        )
    }
}
