use serde_json::{Value, json};

// Check the candidate value against all applicable constraints together.
// A type in a different branch cannot override a const or enum restriction.
fn accepts(schema: &Value, value: &Value) -> bool {
    if let Some(allowed) = schema.as_bool() {
        return allowed;
    }
    if value.is_null() && schema["nullable"] == true {
        return true;
    }
    let matches = |ty: &Value| match ty.as_str() {
        Some("string") => value.is_string(),
        Some("boolean") => value.is_boolean(),
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("array") => value.is_array(),
        Some("object") => value.is_object(),
        Some("null") => value.is_null(),
        _ => false,
    };
    schema
        .get("type")
        .is_none_or(|t| matches(t) || t.as_array().is_some_and(|a| a.iter().any(matches)))
        && schema.get("const").is_none_or(|v| v == value)
        && schema
            .get("enum")
            .is_none_or(|e| e.as_array().is_some_and(|a| a.contains(value)))
        && schema.get("allOf").is_none_or(|a| {
            a.as_array()
                .is_some_and(|a| a.iter().all(|s| accepts(s, value)))
        })
        && schema.get("anyOf").is_none_or(|a| {
            a.as_array()
                .is_some_and(|a| a.iter().any(|s| accepts(s, value)))
        })
        && schema.get("oneOf").is_none_or(|a| {
            a.as_array()
                .is_some_and(|a| a.iter().filter(|s| accepts(s, value)).take(2).count() == 1)
        })
}

fn argument(fields: &[&Value], raw: &str) -> Option<Value> {
    let valid = |v: &Value| fields.iter().all(|s| accepts(s, v));
    let parsed = match raw.trim() {
        "True" | "False" => Some(Value::Bool(raw.trim() == "True")),
        text => serde_json::from_str(text).ok(),
    };
    if let Some(v) = parsed
        && !v.is_string()
        && valid(&v)
    {
        return Some(v);
    }
    let text = Value::String(raw.into());
    valid(&text).then_some(text)
}

// allOf can declare the same property more than once. A closed list of
// declared keys takes priority over permissive extra properties.
#[derive(Default)]
struct Parameters<'a> {
    properties: Vec<&'a serde_json::Map<String, Value>>,
    open: bool,
    closed: bool,
}
impl<'a> Parameters<'a> {
    fn collect(&mut self, schema: &'a Value) -> Option<()> {
        if let Some(props) = schema.get("properties") {
            self.properties.push(props.as_object()?);
        }
        self.open |= schema["additionalProperties"] == true;
        self.closed |= schema["additionalProperties"] == false;
        if let Some(all) = schema.get("allOf") {
            for branch in all.as_array()? {
                self.collect(branch)?;
            }
        }
        Some(())
    }
    fn parameter<'b>(&self, s: &'b str, args: &Value) -> Option<(&'b str, &'b str)> {
        let (key, rest) = s.strip_prefix("<parameter=")?.split_once('>')?;
        if key.trim().is_empty()
            || key.contains('<')
            || key.chars().any(char::is_control)
            || args.get(key).is_some()
        {
            return None;
        }
        let allowed = if self.properties.is_empty() {
            self.open && !self.closed
        } else {
            self.properties.iter().any(|p| p.contains_key(key))
        };
        allowed.then_some((key, rest))
    }
}

// Protect complete quoted examples, never carry an unmatched apostrophe or
// unclosed code span into the next parameter. Backticks close by run length,
// including a Windows path ending in a backslash.
fn literal(before: &str, after: &str) -> bool {
    let tail = after.split_once("</parameter>").map_or(after, |(v, _)| v);
    if let Some(i) = before.rfind('`') {
        let n = before[..=i]
            .bytes()
            .rev()
            .take_while(|&c| c == b'`')
            .count();
        if before[..=i]
            .split(|c| c != '`')
            .filter(|s| s.len() == n)
            .count()
            % 2
            == 1
            && tail.split(|c| c != '`').any(|s| s.len() == n)
        {
            return true;
        }
    }
    // Only an odd run of backslashes escapes a quote. Count both ends
    // of each string, even when the closing quote follows punctuation.
    fn quotes(line: &str, q: char) -> impl Iterator<Item = usize> + '_ {
        line.match_indices(q).filter_map(move |(i, _)| {
            let slashes = line.as_bytes()[..i]
                .iter()
                .rev()
                .take_while(|&&b| b == b'\\')
                .count();
            slashes.is_multiple_of(2).then_some(i)
        })
    }
    let before = before.rsplit_once(['\r', '\n']).map_or(before, |(_, s)| s);
    let tail = tail.split_once(['\r', '\n']).map_or(tail, |(s, _)| s);
    ['"', '\''].into_iter().any(|q| {
        let mut open = None;
        for i in quotes(before, q) {
            open = if open.is_none() { Some(i) } else { None };
        }
        let Some(i) = open else {
            return false;
        };
        // Exclude apostrophes in words, Rust lifetimes and decade abbreviations.
        if before[..i].ends_with(char::is_alphanumeric)
            || (q == '\'' && before[i + 1..].starts_with(char::is_alphanumeric))
        {
            return false;
        }
        quotes(tail, q).next().is_some()
    })
}

fn boundary<'a>(s: &'a str, schema: &Parameters, args: &Value) -> Option<(&'a str, &'a str)> {
    for (i, tag) in s.match_indices("</parameter>") {
        let next = s[i + tag.len()..].trim_start();
        if next.is_empty() || schema.parameter(next, args).is_some() && !literal(&s[..i], next) {
            return Some((&s[..i], next));
        }
    }
    None
}

pub(super) fn parse_call(body: &str, tools: &[Value]) -> Option<super::ToolCall> {
    let (name, mut rest) = body.trim().strip_prefix("<function=")?.split_once('>')?;
    let definition =
        &tools.iter().find(|t| t["function"]["name"] == name)?["function"]["parameters"];
    let mut schema = Parameters::default();
    schema.collect(definition)?;
    rest = rest.strip_suffix("</function>")?.trim();
    let mut args = json!({});
    while !rest.is_empty() {
        let (key, value) = schema.parameter(rest, &args)?;
        args[key] = Value::Null;
        let (raw, next) = boundary(value, &schema, &args)?;
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let fields: Vec<_> = schema
            .properties
            .iter()
            .filter_map(|p| p.get(key))
            .collect();
        args[key] = argument(&fields, raw)?;
        rest = next;
    }
    Some(super::ToolCall {
        name: name.into(),
        arguments: args.to_string(),
    })
}
