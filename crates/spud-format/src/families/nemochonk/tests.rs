use super::*;

fn sample_vocab() -> Vec<Value> {
    let mut vocab: Vec<Value> = (0..64).map(|i| Value::String(format!("t{i}"))).collect();
    for (id, piece) in SPECIAL_TOKEN_PIECES {
        vocab[id as usize] = Value::String(piece.to_owned());
    }
    vocab
}

#[test]
fn special_token_validation_matches_and_rejects_shifts() {
    let tokens = SpecialTokens {
        bos: Some(BOS),
        eos: EOS,
        start: INST_START,
        end: INST_END,
        think: Some([THINK_START, THINK_END]),
        tool: Some([TOOL_CALLS, TOOL_ARGS]),
    };
    let vocab = sample_vocab();
    validate_special_tokens(&vocab, &tokens).unwrap();

    for (id, piece) in SPECIAL_TOKEN_PIECES {
        let mut shifted = vocab.clone();
        shifted[id as usize] = Value::String(format!("{piece}_shifted"));
        let err = validate_special_tokens(&shifted, &tokens)
            .unwrap_err()
            .to_string();
        assert!(err.contains(&id.to_string()), "unexpected error: {err}");
    }

    let mut bad_tok = tokens;
    bad_tok.bos = Some(BOS + 1);
    assert!(validate_special_tokens(&vocab, &bad_tok).is_err());
}
