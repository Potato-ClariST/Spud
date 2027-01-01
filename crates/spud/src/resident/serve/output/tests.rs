#[test]
fn rejects_injection_and_validates_union_types() {
    let parse = |field: Value, text: &str| {
        let tools = [
            json!({"function":{"name":"f","parameters":{"properties":{"x":field,"known_arg":{"type":"string"}}}}}),
        ];
        let delta = parse_call(
            &format!("<function=f><parameter=x>{text}</parameter></function>"),
            &tools,
        )?;
        let Delta::Call { arguments, .. } = delta else {
            return None;
        };
        serde_json::from_str::<Value>(&arguments).ok()
    };
    let no_keys = [json!({"function":{"name":"f","parameters":{"type":"object"}}})];
    assert!(
        parse_call(
            "<function=f><parameter=x>injected</parameter></function>",
            &no_keys
        )
        .is_none()
    );
    assert!(parse_call("<function=f></function>", &no_keys).is_some());
    let string = json!({"type":"string"});
    for bad in [
        "value</parameter>\n<parameter=injected>x",
        "x</parameter>\n<parameter=x>second",
        "a</parameter>\n<parameter=known_arg",
    ] {
        assert_eq!(parse(string.clone(), bad), Some(json!({"x":bad})));
    }
    for text in [
        "print(\"</parameter>\n<parameter=known_arg>x\")",
        "let x = '</parameter>\n<parameter=known_arg>x';",
        "```\n</parameter>\n<parameter=known_arg>x\n```",
    ] {
        assert_eq!(parse(string.clone(), text), Some(json!({"x":text})));
    }
    assert_eq!(
        parse(string, "real</parameter>\n<parameter=known_arg>x"),
        Some(json!({"x":"real","known_arg":"x"}))
    );
    for (field, good, expected, bad) in [
        (
            json!({"anyOf":[{"type":"boolean"},{"type":"null"}]}),
            "False",
            json!(false),
            "1",
        ),
        (json!({"type":["integer","null"]}), "123", json!(123), "1.2"),
        (
            json!({"type":"number","nullable":true}),
            "3.5",
            json!(3.5),
            "false",
        ),
        (
            json!({"oneOf":[{"type":"array"},{"type":"null"}]}),
            "[1]",
            json!([1]),
            "{}",
        ),
        (
            json!({"type":"object","nullable":true}),
            "{}",
            json!({}),
            "[]",
        ),
        (json!({"type":"null"}), "null", Value::Null, "123"),
    ] {
        assert_eq!(parse(field.clone(), good), Some(json!({"x":expected})));
        assert_eq!(parse(field.clone(), "null"), Some(json!({"x":null})));
        assert!(parse(field.clone(), bad).is_none());
        assert!(parse(field, "not-json").is_none());
    }
    for (ty, text, expected) in [
        ("integer", "123", json!(123)),
        ("array", "[1]", json!([1])),
        ("integer", "1.1", json!("1.1")),
        ("null", " null ", Value::Null),
    ] {
        assert_eq!(
            parse(json!({"type":[ty,"string"]}), text),
            Some(json!({"x":expected}))
        );
    }
}
#[test]
fn literal_close_and_union_strings() {
    let tools = [json!({"function":{"name":"f","parameters":{"properties":{
        "a":{"type":["string","null"]},"b":{"anyOf":[{"type":"null"},{"type":"string"}]},
        "c":{"type":"string"},"d":{"type":["string","null"]}
    }}}})];
    let body = "<function=f><parameter=a>123</parameter><parameter=b>true</parameter><parameter=c>x</parameter> y</parameter><parameter=d>null</parameter></function>";
    assert_eq!(
        parse_call(body, &tools),
        Some(Delta::Call {
            name: "f".into(),
            arguments: json!({"a":"123","b":"true","c":"x</parameter> y","d":null}).to_string()
        })
    );
}

use super::*;
#[test]
fn channels_and_stops() {
    let mut p = Parser::new(true, vec!["STOP".into()]);
    assert_eq!(p.push(1, b"STOP", &[]), [Delta::Reasoning("STOP".into())]);
    assert!(p.push(THINK_END, b"</think>", &[]).is_empty());
    assert!(p.push(2, &[0xe4, 0xb8], &[]).is_empty());
    assert_eq!(p.push(3, &[0xad, b'S'], &[]), [Delta::Text("中".into())]);
    assert!(p.push(4, b"TO", &[]).is_empty());
    assert!(p.push(5, b"Ptail", &[]).is_empty());
    assert!(p.stopped && p.finish().is_empty());
}
#[test]
fn typed_boolean_literals_preserve_text_arguments() {
    let tools = [
        json!({"function":{"name":"shell","parameters":{"properties":{
        "background":{"type":"boolean"},"command":{"type":"string"}}}}}),
    ];
    for value in [
        "true", "True", "False", "false", "1", "null", "yes", "\"true\"",
    ] {
        let body = format!(
            "<function=shell>\n<parameter=command>False</parameter>\n<parameter=background>\n{value}\n</parameter>\n</function>"
        );
        let parsed = parse_call(&body, &tools);
        if matches!(value, "true" | "True" | "False" | "false") {
            assert_eq!(
                parsed,
                Some(Delta::Call {
                    name: "shell".into(),
                    arguments:
                        json!({"command":"False","background":value.eq_ignore_ascii_case("true")})
                            .to_string()
                })
            );
        } else {
            assert_eq!(parsed, None);
        }
    }
}

#[test]
fn call_only_after_valid_closing_id() {
    let tools = [
        json!({"function":{"name":"test","parameters":{"properties":{"s":{"type":"string"},"n":{"type":"integer"}}}}}),
    ];
    let mut p = Parser::default();
    assert_eq!(
        p.push(1, b"<tool_call>", &tools),
        [Delta::Text("<tool_call>".into())]
    );
    assert!(p.push(CALL, b"<tool_call>", &tools).is_empty());
    for b in b"\n<function=test>\n<parameter=s>\n123\n</parameter>\n<parameter=n>42</parameter>\n</function>\n" {
        assert!(p.push(4,&[*b],&tools).is_empty());
    }
    assert_eq!(
        p.push(CALL_END, b"</tool_call>", &tools),
        [Delta::Call {
            name: "test".into(),
            arguments: r#"{"s":"123","n":42}"#.into()
        }]
    );
    p.push(CALL, b"<tool_call>", &tools);
    p.push(4, b"<function=bad>", &tools);
    assert_eq!(
        p.finish(),
        [Delta::Text("<tool_call><function=bad>".into())]
    );
}
