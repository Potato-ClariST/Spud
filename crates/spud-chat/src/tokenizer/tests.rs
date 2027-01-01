use super::*;
#[test]
fn long_unicode_word_never_splits_a_codepoint() {
    let mut ranks: Ranks = (0..=255).map(|b| (vec![b], u32::from(b))).collect();
    ranks.insert("港".as_bytes().to_vec(), 256);
    let mut out = vec![];
    let word = "a".repeat(MAX_WORD_BYTES - 1) + "港";
    bpe(&ranks, word.as_bytes(), &mut out);
    assert_eq!(out.last(), Some(&256));
}
#[test]
fn long_word_is_bounded() {
    let ranks = HashMap::from([(vec![b'x'], 42)]);
    let mut ids = Vec::new();
    bpe(&ranks, &vec![b'x'; MAX_WORD_BYTES + 1], &mut ids);
    assert_eq!(ids, vec![42; MAX_WORD_BYTES + 1]);
}
#[test]
fn boundaries() {
    let mut words = Vec::new();
    split("We're   中e\u{301}42! \r\n   ", |s| {
        words.push(s.to_string())
    });
    assert_eq!(
        words,
        [
            "We",
            "'re",
            "  ",
            " 中e\u{301}",
            "4",
            "2",
            "!",
            " \r\n",
            "   "
        ]
    );
    assert_eq!(bytes("ĠÃ©Ċ").unwrap(), " é\n".as_bytes());
}
#[test]
fn merge_priority_and_stale_neighbors() {
    let mut ranks: Ranks = (0..=255).map(|i| (vec![i], i as u32)).collect();
    for (i, s) in ["bc", "ab", "abc", "aa"].iter().enumerate() {
        ranks.insert(s.as_bytes().to_vec(), 256 + i as u32);
    }
    let mut out = Vec::new();
    bpe(&ranks, b"abcaaa", &mut out);
    assert_eq!(out, [258, 259, 97]);
}

#[test]
fn missing_tokenizer_assets_are_errors() {
    let assets = Assets::new();
    assert!(piece(&assets, 0).is_err());
    assert!(Tokenizer::new(&assets).is_err());
    assert!(crate::chat::Encoder::new(&assets).is_err());
}
