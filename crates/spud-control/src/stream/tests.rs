use super::*;
#[test]
fn fragmented_tool() {
    let mut s = String::new();
    for d in [
        json!({"role":"assistant","content":""}),
        json!({"reasoning_content":"ok"}),
        json!({"tool_calls":[{"type":"function","index":0,"id":"a","function":{"name":"lookup","arguments":"{"}}]}),
        json!({"tool_calls":[{"index":0,"function":{"arguments":"\"key\":\"abc\"}"}}]}),
        json!({}),
    ] {
        let finish = d.eq(&json!({})).then_some("tool_calls");
        s += &format!(
            "data: {}\n",
            json!({"id":"x","choices":[{"index":0,"finish_reason":finish,"delta":d}]})
        );
    }
    s += "data: {\"id\":\"x\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4,\"total_tokens\":7,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n";
    assert!(parse(s.as_bytes(), Instant::now()).is_err());
    s += "data: [DONE]\n";
    let mut answer = parse(s.as_bytes(), Instant::now()).unwrap();
    assert!(answer.lookup());
    answer.calls[0].1 = r#"["abc"]"#.into();
    assert!(!answer.lookup());
    assert!(
        parse(
            s.replace("\"total_tokens\":7", "\"total_tokens\":8")
                .as_bytes(),
            Instant::now()
        )
        .is_err()
    );
}
