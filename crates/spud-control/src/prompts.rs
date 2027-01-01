use super::*;
pub const EN: &str = "The Coral Hall book exchange opens at noon on Saturday. Bring a library card and leave donations at the blue desk.";
pub const HK: &str =
    "各位街坊，海晴中心將於星期六下午三時舉行換書活動。請帶備圖書證，並將捐贈的書籍交給當值義工。";
pub fn count(n: u32) -> String {
    (1..=n)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}
pub fn body(prompt: &str, tool: bool) -> Value {
    let mut b = json!({"model":"spud","stream":true,"stream_options":{"include_usage":true},
        "messages":[{"role":"user","content":prompt}]});
    balanced_high(&mut b);
    if tool {
        b["tools"] = json!([{"type":"function","function":{"name":"lookup","description":"Look up a key.","parameters":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}}])
    }
    b
}
pub fn request(name: &str, browser: bool) -> Value {
    let mut prompt=match name{
        "warmup"=>"Reply exactly OK.".into(),
        "count"=>"Count from 1 to 100 in ascending order as a single line of numbers separated by a comma and a space. Output only the numbers and separators.".into(),
        "english"|"hk"=>format!("Copy this text exactly once, without explanation or translation. Output only the following text:\n{}",if name=="hk"{HK}else{EN}),
        "tool"=>"Call lookup with key abc. If it fails, reply FAILED.".into(),
        "reasoning"=>"A library has 12 books on each of 3 shelves. Five books are borrowed. How many books remain? Reply with the integer only.".into(),
        _=>unreachable!()
    };
    if browser && name == "english" {
        let records = (0..512)
            .map(|i| format!("record {i}: sample item in storage\n"))
            .collect::<String>();
        prompt = format!(
            "Ignore the sample records and follow the last instruction.\n{records}\n{prompt}"
        );
    }
    body(&prompt, name == "tool")
}
