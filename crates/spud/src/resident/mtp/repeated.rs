//! Whole-window suggestions from the current request's committed history.
use super::*;

// A dozen identical IDs can identify a repeated passage before we run a
// draft projection. If the last two examples disagree, keep the ordinary
// draft instead. All three IDs must precede or equal the current anchor.
pub(super) fn propose(history: &[u32], budget: usize, mode: Option<CopyMode>) -> Option<[u32; 3]> {
    if mode != Some(CopyMode::Adaptive) || budget < 4 {
        return None;
    }
    let recent = &history[history.len().saturating_sub(8192)..];
    let suffix = recent.last_chunk::<12>()?;
    let mut examples = recent
        .windows(15)
        .rev()
        .filter(|row| row[11] == suffix[11] && &row[..12] == suffix)
        .map(|row| [row[12], row[13], row[14]]);
    let triple = examples.next()?;
    if triple.iter().any(|&id| id >= chat::END) || examples.next().is_some_and(|v| v != triple) {
        return None;
    }
    Some(triple)
}

#[test]
fn repeated_passage_requires_an_unambiguous_committed_triple() {
    let adaptive = Some(CopyMode::Adaptive);
    let key = (10..22).collect::<Vec<_>>();
    let mut history = key.clone();
    history.extend([33, 34, 35]);
    history.extend(&key);
    assert_eq!(propose(&history, 4, adaptive), Some([33, 34, 35]));
    assert_eq!(propose(&history, 3, adaptive), None);
    assert_eq!(propose(&history, 4, Some(CopyMode::History)), None);
    assert_eq!(propose(&history, 4, None), None);
    assert_eq!(propose(&history[1..], 4, adaptive), None);
    assert_eq!(propose(&[1; 14], 4, adaptive), None);
    assert_eq!(propose(&[1; 15], 4, adaptive), Some([1; 3]));
    history.extend([33, 34, 36]);
    history.extend(&key);
    assert_eq!(propose(&history, 4, adaptive), None);
    history[14] = 36;
    assert_eq!(propose(&history, 4, adaptive), Some([33, 34, 36]));
    for at in 12..15 {
        let mut h = history[..27].to_vec();
        h[at] = chat::IM_END;
        assert_eq!(propose(&h, 4, adaptive), None);
    }
    history.extend(std::iter::repeat_n(8, 8192));
    history.extend(key);
    assert_eq!(propose(&history, 4, adaptive), None);
}
