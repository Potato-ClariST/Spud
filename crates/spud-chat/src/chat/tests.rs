use super::*;

#[test]
fn names_are_validated_before_prompt_rendering() {
    for name in [
        "a b",
        "a;ignore",
        "abc\nx",
        "foo>",
        "🧪",
        &"x".repeat(65),
        "safe.0-x_y",
    ] {
        let mut req: Request =
            serde_json::from_value(json!({"messages":[{"role":"user","content":"hi"}],
                "tools":[{"type":"function","function":{"name":name}}],
                "tool_choice":{"type":"function","function":{"name":name}}}))
            .unwrap();
        let ok = name == "safe.0-x_y";
        assert_eq!(req.validate_choice().is_ok(), ok);
        req.tool_choice = None;
        assert_eq!(req.validate_choice().is_ok(), ok);
        assert_eq!(req.normalize().is_ok(), ok);
    }
}
#[test]
fn text_token_boundaries() {
    for id in 248043..=248070 {
        assert_eq!(
            is_text_token(id),
            matches!(id, 0..=248046 | 248058..=248069)
        );
        assert_eq!(terminal(id), matches!(id, 248044 | 248046));
    }
}

#[test]
fn tool_order_and_argument_types() -> Result<()> {
    let mut request: Request = serde_json::from_value(json!({
        "messages":[
            {"role":"assistant","tool_calls":[{"id":"b"},{"id":"a"}]},
            {"role":"tool","tool_call_id":"a","content":"second"},
            {"role":"tool","tool_call_id":"b","content":"first"}
        ],
        "chat_template_kwargs":{"enable_thinking":false}
    }))?;
    request.normalize()?;
    assert_eq!(request.effort()?, "off");
    assert_eq!(request.messages[1].content, "first");
    request.messages[1].tool_call_id = Some("unknown".into());
    request.messages.swap(1, 2);
    request.normalize()?;
    assert_eq!(request.messages[1].content, "second");
    let body =
        call_body(&json!({"function":{"name":"run","arguments":r#"{"z":"  a  ","a":[2,true]}"#}}))?;
    assert_eq!(
        body,
        "<function=run>\n<parameter=z>\n  a  \n</parameter>\n<parameter=a>\n[2, true]\n</parameter>\n</function>\n"
    );
    assert!(call_body(&json!({"name":"run","arguments":"{"})).is_err());
    assert!(parts(&json!([{"type":"image_url"}])).is_err());
    Ok(())
}

fn parsed(parameters: Value, body: &str) -> Option<Value> {
    let tools = [json!({"function":{"name":"f","parameters":parameters}})];
    let call = tool::parse_call(&format!("<function=f>{body}</function>"), &tools)?;
    serde_json::from_str(&call.arguments).ok()
}

#[test]
fn code_boundaries_require_complete_fresh_keys() {
    let schema = json!({"properties":{"code":{"type":"string"},"next":{"type":"integer"}}});
    for code in [
        "struct Decoder<'a> { data: &'a str }",
        "struct Decoder<'a>",
        "'90s",
        "`C:\\`",
        "````rust\nstruct D<'a>\n````",
        "hi</parameter>\n<parameter=unknown>x",
        "hi</parameter>\n<parameter=code>x",
        "hi</parameter>\n<parameter=next",
        "hi</parameter>\n<parameter=>x",
    ] {
        let body = format!("<parameter=code>{code}</parameter>\n<parameter=next>4</parameter>");
        assert_eq!(
            parsed(schema.clone(), &body),
            Some(json!({"code":code,"next":4}))
        );
    }
    assert_eq!(
        parsed(
            schema,
            "<parameter=next>1</parameter><parameter=code>a</parameter><parameter=next>2</parameter>"
        ),
        Some(json!({"next":1,"code":"a</parameter><parameter=next>2"}))
    );
}

#[test]
fn balanced_quotes_do_not_swallow_the_next_parameter() {
    let schema = json!({"properties":{"old":{"type":"string"},"new":{"type":"string"}}});
    for (old, new) in [
        (r#"println!("hi!");"#, r#"println!("bye!");"#),
        (r#""{}""#, r#""/a/b/""#),
        (r#""/a/b/""#, r#""{}""#),
        ("'!'", "'?'"),
        (r#""say \"hi!""#, r#""next""#),
        (r#""C:\\""#, r#""D:\\""#),
    ] {
        for pad in ["\n", ""] {
            let body = format!(
                "<parameter=old>{pad}{old}{pad}</parameter>\n<parameter=new>{pad}{new}{pad}</parameter>"
            );
            assert_eq!(
                parsed(schema.clone(), &body),
                Some(json!({"old":old,"new":new}))
            );
        }
    }
}

#[test]
fn quoted_parameter_examples_require_an_unescaped_closing_quote() {
    let schema = json!({"properties":{"old":{"type":"string"},"new":{"type":"string"}}});
    for old in [
        "print(\"</parameter>\n<parameter=new>x\")",
        "let x = '</parameter>\n<parameter=new>x';",
        r#"print("\"</parameter><parameter=new>x")"#,
    ] {
        let body = format!("<parameter=old>{old}</parameter><parameter=new>ok</parameter>");
        assert_eq!(
            parsed(schema.clone(), &body),
            Some(json!({"old":old,"new":"ok"}))
        );
    }
    for new in [r#"a\"b"#, "first\n\"later\""] {
        let body = format!("<parameter=old>\"open</parameter><parameter=new>{new}</parameter>");
        assert_eq!(
            parsed(schema.clone(), &body),
            Some(json!({"old":"\"open","new":new}))
        );
    }
}

#[test]
fn schema_composition_unknown_keys_and_null() {
    let arg = |schema, text: &str| parsed(schema, &format!("<parameter=x>{text}</parameter>"));
    for schema in [
        Value::Null,
        json!({}),
        json!({"properties":{},"additionalProperties":true}),
    ] {
        assert!(arg(schema, "1").is_none());
    }
    assert_eq!(
        arg(json!({"type":"object","additionalProperties":true}), "1"),
        Some(json!({"x":1}))
    );
    let cases = json!({"allOf":[{"properties":{"x":{"type":["string","null"]}}},
        {"properties":{"x":{"anyOf":[{"enum":["1","true"]},{"const":null}]}}}]});
    assert_eq!(arg(cases.clone(), " null "), Some(json!({"x":null})));
    assert_eq!(arg(cases.clone(), "1"), Some(json!({"x":"1"})));
    assert!(arg(cases, "2").is_none());
    let s = json!({"properties":{"x":{"allOf":[{"oneOf":[{"const":true},{"enum":[3,5]}]},{"enum":[3,true]}]}}});
    assert_eq!(arg(s.clone(), "true"), Some(json!({"x":true})));
    assert_eq!(arg(s.clone(), "3"), Some(json!({"x":3})));
    assert!(arg(s, "5").is_none());
}
