// Each reload rereads the pack. Take roughly 10% steps, rounded up to
// 50 experts for large placements, and bound total startup time.
pub(in crate::resident::serve) fn next_placement(
    current: usize,
    floor: usize,
    reloads: usize,
) -> Option<usize> {
    if reloads >= 3 || current <= floor {
        return None;
    }
    let step = current.div_ceil(10);
    let step = if step < 50 {
        step
    } else {
        step.next_multiple_of(50)
    };
    Some((current - step).max(floor))
}
