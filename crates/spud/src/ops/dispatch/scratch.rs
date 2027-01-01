//! Byte counts describe the actual activation ABI, including terminal
//! transposed-tile reads. A rejected size must never become a short span.
use super::linear::{EVEN, EVEN_STORED, FLOAT, HALF};

pub(in crate::resident) fn packed_bytes(layout: u32, k: usize, rows: usize) -> Option<usize> {
    let (unit, guard) = match layout {
        0 | EVEN | EVEN_STORED => (32, 0),
        1..=3 => (128, 64),
        _ => return None,
    };
    if k == 0 || !k.is_multiple_of(unit) {
        return None;
    }
    rows.checked_add(guard)?
        .checked_mul(k / 32)?
        .checked_mul(36)
}

pub(in crate::resident) fn activation_bytes(layout: u32, k: usize, rows: usize) -> Option<usize> {
    match layout {
        FLOAT if k > 0 => rows.checked_mul(k)?.checked_mul(4),
        HALF if k > 0 && k.is_multiple_of(16) => rows.checked_mul(k)?.checked_mul(2),
        _ => packed_bytes(layout, k, rows),
    }
}

#[test]
fn scratch_respects_native_tail_guard_and_overflow() {
    for layout in [0, EVEN, EVEN_STORED] {
        assert_eq!(activation_bytes(layout, 32, 3), Some(108));
        assert_eq!(activation_bytes(layout, 33, 3), None);
    }
    for layout in 1..=3 {
        assert_eq!(activation_bytes(layout, 128, 3), Some(67 * 144));
        assert_eq!(activation_bytes(layout, 96, 3), None);
    }
    assert_eq!(activation_bytes(HALF, 2048, 130), Some(532480));
    assert_eq!(activation_bytes(FLOAT, 2048, 130), Some(1064960));
    for layout in 0..=8 {
        assert_eq!(activation_bytes(layout, 0, 1), None);
        assert_eq!(activation_bytes(layout, 256, usize::MAX), None);
    }
}
