//! Shared calibration and comparison inputs.
use serde_json::{Value, json};

pub fn input(model: &str, prompt: &str, n: usize) -> Value {
    json!({"model":model,"max_tokens":n,"temperature":0,"reasoning_effort":"off",
        "messages":[{"role":"user","content":prompt}]})
}

// Keep a fixed seed across placements. Validate visible answers separately
// so a different reasoning length cannot pass as a truncated completion.
pub fn balanced_high(request: &mut Value) {
    for (key, value) in json!({"temperature":0.7,"top_k":20,"top_p":0.9,"min_p":0,
        "presence_penalty":0,"frequency_penalty":0,"seed":42,"reasoning_effort":"high",
        "max_tokens":4096,"fit_context":true})
    .as_object()
    .unwrap()
    {
        request[key] = value.clone();
    }
}

pub fn coding(model: &str) -> (Value, String) {
    let numbers = (1..=100)
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let expected = format!("values = [{numbers}]");
    let source = (1..=96)
        .map(|i| format!("def add_{i}(x):\n    return x + {i}\n"))
        .collect::<String>();
    let prompt = format!(
        "Read this Python module. Copy only the final assignment verbatim, without Markdown or commentary.\n{source}\n{expected}"
    );
    (input(model, &prompt, 128), expected)
}
