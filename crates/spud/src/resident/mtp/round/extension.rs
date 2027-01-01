//! Decide whether a third draft token is worth verifying.
use super::{VOCAB, chat, terminal};

// Prefer six tokens, then four, including both MTP predictions. A match
// on just the anchor and predictions needs agreement between the two
// most recent examples. Only committed successors can be proposed.
fn continuation(history: &[u32], drafts: &[u32]) -> Option<u32> {
    let recent = &history[history.len().saturating_sub(8192)..];
    let short = recent.last_chunk::<2>()?;
    let long = recent.last_chunk::<4>();
    let mut fallback = None;
    let mut examples = [None; 2];
    for (at, w) in recent.windows(4).enumerate().rev() {
        if w[0] != short[1] || w[1..3] != *drafts {
            continue;
        }
        if let Some(slot) = examples.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some(w[3]);
        }
        if at == 0 || recent[at - 1] != short[0] {
            continue;
        }
        if at >= 3 && long.is_some_and(|key| recent[at - 3..at - 1] == key[..2]) {
            return (w[3] < chat::END).then_some(w[3]);
        }
        fallback.get_or_insert(w[3]);
    }
    if fallback.is_none() && examples[0] == examples[1] {
        fallback = examples[0];
    }
    fallback.filter(|&id| id < chat::END)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Extension {
    Stop,
    Copy(u32),
    Predict,
}

// Keep a seven-token history match (five committed IDs and both drafts).
// A shorter match is useful evidence for extending, but the next ID is
// less reliable. Ask the draft to resolve it when both winners are clear.
pub(super) fn extend_pair(history: &[u32], pair: &[u32], margins: Option<[u32; 2]>) -> Extension {
    extend_threshold(history, pair, margins, 3.5)
}

pub(super) fn extend_threshold(
    history: &[u32],
    pair: &[u32],
    margins: Option<[u32; 2]>,
    threshold: f32,
) -> Extension {
    if pair
        .iter()
        .any(|&id| u64::from(id) >= VOCAB || terminal(id))
    {
        return Extension::Stop;
    }
    if margins.is_some()
        && let Some(suffix) = history.last_chunk::<5>()
        && let Some(w) = history[history.len().saturating_sub(8192)..]
            .windows(8)
            .rev()
            .find(|w| {
                w[7] < chat::END && w[4] == suffix[4] && w[5..7] == *pair && w[..4] == suffix[..4]
            })
    {
        return Extension::Copy(w[7]);
    }
    let next = continuation(history, pair);
    let threshold = if next.is_some() { 2.0 } else { threshold };
    if let Some(bits) = margins
        && bits
            .map(f32::from_bits)
            .iter()
            .all(|&gap| gap.is_finite() && gap >= threshold)
    {
        return Extension::Predict;
    }
    next.map_or(Extension::Stop, Extension::Copy)
}

#[test]
fn adaptive_extension_prefers_long_matches_and_requires_two_confident_predictions() {
    let strong = 3.5f32.to_bits();
    let gaps = Some([strong; 2]);
    let pair = [5, 6];
    let history = [3, 4, 5, 6, 9, 3, 4];
    let long = [7, 8, 1, 3, 4, 5, 6, 9, 7, 8, 1, 3, 4];
    assert_eq!(extend_pair(&long, &pair, gaps), Extension::Copy(9));
    // A newer six-token match must not hide a longer one in adaptive mode.
    let conflict = [
        7, 8, 1, 3, 4, 5, 6, 9, 0, 8, 1, 3, 4, 5, 6, 10, 7, 8, 1, 3, 4,
    ];
    assert_eq!(extend_pair(&conflict, &pair, None), Extension::Copy(10));
    for margins in [gaps, Some([0; 2])] {
        assert_eq!(extend_pair(&conflict, &pair, margins), Extension::Copy(9));
    }
    assert_eq!(extend_pair(&history, &pair, gaps), Extension::Predict);
    for (gap, expected) in [(1.99_f32, Extension::Copy(9)), (2., Extension::Predict)] {
        assert_eq!(
            extend_pair(&history, &pair, Some([strong, gap.to_bits()])),
            expected
        );
    }
    assert_eq!(extend_pair(&history, &pair, None), Extension::Copy(9));
    let miss = &history[..2];
    assert_eq!(extend_pair(miss, &pair, gaps), Extension::Predict);
    assert_eq!(extend_pair(miss, &pair, None), Extension::Stop);
    let moderate = Some([2.0f32.to_bits(); 2]);
    assert_eq!(extend_pair(miss, &pair, moderate), Extension::Stop);
    assert_eq!(
        extend_threshold(miss, &pair, moderate, 2.0),
        Extension::Predict
    );
    for weak in [3.49_f32, f32::NAN, f32::INFINITY] {
        for margins in [[weak.to_bits(), strong], [strong, weak.to_bits()]] {
            assert_eq!(extend_pair(miss, &pair, Some(margins)), Extension::Stop);
        }
    }
    for pair in [[chat::END, 6], [5, chat::END], [5, u32::MAX]] {
        assert_eq!(extend_pair(miss, &pair, gaps), Extension::Stop);
    }
}

#[test]
fn copy_requires_two_predictions_and_a_committed_successor() {
    let mut ids = vec![1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 8, 1, 2, 3, 4];
    assert_eq!(continuation(&ids, &[5, 6]), Some(8));
    assert_eq!(continuation(&ids, &[5, 9]), None);
    assert_eq!(continuation(&ids[..3], &[5, 6]), None);
    assert_eq!(continuation(&ids[14..], &[5, 6]), None);
    ids[13] = chat::END;
    assert_eq!(continuation(&ids, &[5, 6]), None);
    ids[7] = 0;
    assert_eq!(continuation(&ids, &[5, 6]), Some(7));
    assert_eq!(continuation(&[3, 4, 5, 6, 9, 3, 4], &[5, 6]), Some(9));
    assert_eq!(continuation(&[4, 5, 6, 9, 3, 4], &[5, 6]), None);
    assert_eq!(
        continuation(&[4, 5, 6, 9, 4, 5, 6, 9, 3, 4], &[5, 6]),
        Some(9)
    );
    assert_eq!(continuation(&[4, 5, 6, 9, 4, 5, 6, 8, 3, 4], &[5, 6]), None);
    ids.splice(14..14, std::iter::repeat_n(0, 8192));
    assert_eq!(continuation(&ids, &[5, 6]), None);
}
