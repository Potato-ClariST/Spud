//! Strided heads with a 64-channel NeoX prefix and shared FP64 angles.
use super::*;

/// Both the row address and the last position must fit the HIP index type.
pub(super) fn fits(
    x: Span,
    heads: usize,
    rows: usize,
    stride: usize,
    first: usize,
    step: usize,
) -> bool {
    let Some(elements) = rows.checked_mul(heads).and_then(|n| n.checked_mul(stride)) else {
        return false;
    };
    elements > 0
        && elements <= x.size() / 4
        && u32::try_from(elements).is_ok()
        && step > 0
        && u32::try_from(step).is_ok()
        && (rows - 1)
            .checked_mul(step)
            .and_then(|n| n.checked_add(first))
            .is_some_and(|last| u32::try_from(last).is_ok())
}

pub struct Prefix {
    pub heads: usize,
    pub rows: usize,
    pub stride: usize,
    pub step: usize,
}

pub enum Stripe {
    Text {
        first: usize,
    },
    Image {
        base: usize,
        first: usize,
        width: usize,
    },
}

impl Prefix {
    pub fn apply(self, g: &Gpu, x: Span, stripe: Stripe) -> Result<()> {
        let Self {
            heads,
            rows,
            stride,
            step,
        } = self;
        let start = match stripe {
            Stripe::Text { first } => first,
            Stripe::Image { base, first, width } => {
                ensure!(width > 0 && u32::try_from(width).is_ok());
                base.checked_add(first).context("image position overflow")?
            }
        };
        ensure!(
            stride >= 64 && fits(x, heads, rows, stride, start, step),
            "invalid rotary prefix"
        );
        match stripe {
            Stripe::Text { first } => {
                grid!(
                    g,
                    c"rotate",
                    rows,
                    1,
                    32,
                    x,
                    stride as u32,
                    first as u32,
                    step as u32,
                    heads as u32
                );
            }
            Stripe::Image { base, first, width } => {
                grid!(
                    g,
                    c"rotate_image",
                    heads,
                    rows,
                    32,
                    x,
                    stride as u32,
                    base as u32,
                    step as u32,
                    first as u32,
                    width as u32
                );
            }
        }
        Ok(())
    }
}

#[test]
fn strided_prefix_bounds() {
    let x = /* SAFETY: layout test only. */ unsafe { Span::from_addr(16, 2 * 3 * 128 * 4) };
    let end = u32::MAX as usize;
    assert!(fits(x, 2, 3, 128, end - 8, 4));
    assert!(!fits(x, 2, 3, 128, end - 7, 4));
    assert!(!fits(x, 2, 3, 129, 1, 1));
    assert!(!fits(x, 2, 0, 128, 1, 1));
    assert!(!fits(x, usize::MAX, 3, 128, 0, 1));
}
