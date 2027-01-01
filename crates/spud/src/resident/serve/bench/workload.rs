//! Deterministic tuning requests. One turn covers a multi-tile prompt and a
//! fixed number of greedy decode steps, so length and sampling never differ
//! between candidates.
use super::*;

pub(super) const DECODE: usize = 192;
/// Limit used to size expert loans, as in a long reply. Decoding stops at
/// DECODE tokens.
const LIMIT: usize = 32768;
/// Vendored and pinned, so the workload does not change with Spud's source.
const SOURCE: &str = include_str!("../../../../../../third_party/llama.cpp/ggml/include/ggml.h");

/// A code review request with about `request_rows` tokens.
pub(super) fn reference(pack: &Model, model: &str, ctx: u64) -> Result<Value> {
    let assets = &pack.inventory.tokenizer;
    let target = tune::request_rows(ctx) - 64;
    let source = SOURCE.replace("\r\n", "\n");
    let ids = crate::tokenizer::encode(assets, &source)?;
    let mut bytes = 0;
    for &id in ids.iter().take(target) {
        bytes += crate::tokenizer::piece(assets, id)?.len();
    }
    let text = &source[..source.floor_char_boundary(bytes.min(source.len()))];
    let text = text.rsplit_once('\n').map_or(text, |(head, _)| head);
    let mut body = input(
        model,
        &format!(
            "Review this C header. Explain the purpose of each part in order, in detail, with an example call for every function you mention.\n\n{text}"
        ),
        LIMIT,
    );
    body["fit_context"] = true.into();
    Ok(body)
}

/// Everything the model wrote. A low-bit quant may think although thinking is
/// off and then reach the cap before its answer.
pub(super) fn written(data: &Value) -> String {
    let m = &data["choices"][0]["message"];
    ["reasoning_content", "content"]
        .map(|k| m[k].as_str().unwrap_or(""))
        .join("\n")
}

/// Reject numerically broken output. Quality differences between quants are
/// for the acceptance suite.
pub(super) fn coherent(text: &str) -> bool {
    let words: std::collections::HashSet<_> = text.split_whitespace().collect();
    words.len() >= 8 && !text.contains('\u{fffd}')
}

pub(super) fn finite(m: &Value) -> Result<()> {
    for key in ["prefill_tps", "decode_tps", "p95_ms", "ttft_s", "total_s"] {
        ensure!(
            m[key].as_f64().is_some_and(|v| v.is_finite() && v > 0.),
            "invalid {key}"
        );
    }
    Ok(())
}

pub(super) fn lookup(model: &str) -> Value {
    let mut tool = input(model, "Call lookup with key abc.", 96);
    tool["tools"] = json!([{"type":"function","function":{"name":"lookup","description":"Look up a key.","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}}]);
    tool
}

pub(super) fn called_lookup(data: &Value) -> bool {
    let calls = &data["choices"][0]["message"]["tool_calls"];
    let call = &calls[0]["function"];
    let args =
        serde_json::from_str::<Value>(call["arguments"].as_str().unwrap_or("")).unwrap_or_default();
    calls.as_array().is_some_and(|c| c.len() == 1)
        && call["name"] == "lookup"
        && args["key"] == "abc"
}

#[test]
fn broken_text_is_rejected_without_comparing_wording() {
    assert!(coherent(
        "This header declares the tensor library and its public API."
    ));
    assert!(!coherent(""));
    assert!(!coherent(&"!".repeat(192)));
    assert!(!coherent(&"the ".repeat(192)));
    let thinking = json!({"choices":[{"message":{"content":"",
        "reasoning_content":"The user wants a review of this header, so list each part."}}]});
    assert!(coherent(&written(&thinking)));
    assert!(!coherent(&written(&json!({}))));
}
