//! GGUF templates run in an isolated environment with no loader.
use super::*;
use dialect::ImageSink;
mod video;
use minijinja::{Environment, Error, ErrorKind, Value as J};
use regex::Regex;
use spud_format::SpecialTokens;
use std::sync::LazyLock;
const LIMIT: usize = 4 << 20;
struct Output(Vec<u8>);
impl io::Write for Output {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        if src.len() > LIMIT - self.0.len() {
            return Err(io::Error::other("chat prompt too long"));
        }
        self.0.extend_from_slice(src);
        Ok(src.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
fn invalid(s: &str) -> Error {
    Error::new(ErrorKind::InvalidOperation, s.to_owned())
}
fn py_json_dumps(v: &minijinja::Value) -> std::result::Result<String, Error> {
    let mut out = Output(Vec::new());
    v.serialize(&mut serde_json::Serializer::with_formatter(
        &mut out, Spaced,
    ))
    .map_err(|e| invalid(&e.to_string()))?;
    String::from_utf8(out.0).map_err(|_| invalid("invalid UTF-8"))
}
fn environment(py_json: bool) -> Environment<'static> {
    let mut env = Environment::new();
    env.set_fuel(Some(250_000));
    env.set_recursion_limit(48);
    env.set_debug(false);
    if py_json {
        env.add_filter("tojson", |v: minijinja::Value| py_json_dumps(&v));
    }
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<String, Error> { Err(invalid(&msg)) },
    );
    env.add_function("strftime_now", |fmt: String| {
        if fmt.len() > 128 {
            return Err(invalid("date format too long"));
        }
        let now = chrono::Local::now();
        let mut out = String::new();
        write!(&mut out, "{}", now.format(&fmt)).map_err(|_| invalid("invalid date format"))?;
        Ok(out)
    });
    env.set_unknown_method_callback(|_, obj, key, args| match (key, args) {
        ("get", [name]) | ("get", [name, _]) => {
            let item = obj.get_item(name)?;
            Ok(if item.is_undefined() {
                args.get(1).cloned().unwrap_or(J::UNDEFINED)
            } else {
                item
            })
        }
        ("split", [sep]) => {
            let text = obj.as_str().ok_or_else(|| invalid("expected text"))?;
            let sep = sep
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| invalid("expected separator"))?;
            Ok(J::from_iter(text.split(sep)))
        }
        ("strip" | "lstrip" | "lower" | "upper", []) => {
            let text = obj.as_str().ok_or_else(|| invalid("expected text"))?;
            Ok(match key {
                "strip" => J::from(text.trim()),
                "lstrip" => J::from(text.trim_start()),
                "lower" => J::from(text.to_lowercase()),
                _ => J::from(text.to_uppercase()),
            })
        }
        ("replace", [a, b]) => {
            let text = obj.as_str().ok_or_else(|| invalid("expected text"))?;
            let a = a.as_str().ok_or_else(|| invalid("expected text"))?;
            let b = b.as_str().ok_or_else(|| invalid("expected text"))?;
            if text.len().saturating_add(
                text.matches(a)
                    .count()
                    .saturating_mul(b.len().saturating_sub(a.len())),
            ) > LIMIT
            {
                return Err(invalid("replacement too long"));
            }
            Ok(J::from(text.replace(a, b)))
        }
        ("items" | "keys" | "values", []) if obj.kind() == minijinja::value::ValueKind::Map => {
            let mut out = Vec::new();
            for k in obj.try_iter()? {
                let value = obj.get_item(&k)?;
                out.push(match key {
                    "items" => J::from(vec![k, value]),
                    "keys" => k,
                    _ => value,
                });
            }
            Ok(J::from(out))
        }
        ("rstrip", []) => {
            let text = obj.as_str().ok_or_else(|| invalid("expected text"))?;
            Ok(J::from(text.trim_end()))
        }
        ("rstrip", [chars]) => {
            let text = obj.as_str().ok_or_else(|| invalid("expected text"))?;
            let chars = chars.as_str().ok_or_else(|| invalid("expected string"))?;
            Ok(J::from(text.trim_end_matches(|c| chars.contains(c))))
        }
        ("startswith", [prefix]) => {
            let text = obj.as_str().ok_or_else(|| invalid("expected text"))?;
            let prefix = prefix.as_str().ok_or_else(|| invalid("expected string"))?;
            Ok(J::from(text.starts_with(prefix)))
        }
        ("endswith", [suffix]) => {
            let text = obj.as_str().ok_or_else(|| invalid("expected text"))?;
            let suffix = suffix.as_str().ok_or_else(|| invalid("expected string"))?;
            Ok(J::from(text.ends_with(suffix)))
        }
        _ => Err(invalid("unsupported method")),
    });
    env
}
fn render(source: &str, ctx: Value, py_json: bool) -> Result<String> {
    ensure!(source.len() <= 262144, "chat template exceeds limit");
    let env = environment(py_json);
    // Hugging Face marks training spans with these no-output tags.
    static GENERATION: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\{%(-?)\s*(?:end)?generation\s*(-?)%\}").unwrap());
    let source = GENERATION.replace_all(source, "{#${1} span ${2}#}");
    let template = env.template_from_str(&source)?;
    let mut out = Output(Vec::new());
    template.render_captured_to(ctx, &mut out)?;
    Ok(String::from_utf8(out.0)?)
}
pub(super) struct Dialect {
    template: String,
    tokens: SpecialTokens,
    controls: HashMap<String, u32>,
    pattern: Regex,
    bos: String,
    eos: String,
    muse: bool,
    nemochonk: bool,
}
// Statements, tests and comparisons must see ordinary literal strings.
// Only emitted checkpoint literals can create additional control IDs.
fn mark_output(source: &str, pattern: &Regex, marker: &str) -> String {
    static TAG: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
        r#"(?s)\{\{(?:[^'"}]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\}[^\}])*\}\}|\{%.*?%\}|\{#.*?#\}"#
    ).unwrap()
    });
    let mark = |s: &str| {
        pattern
            .replace_all(s, |m: &regex::Captures<'_>| {
                format!("{marker}{}{marker}", &m[0])
            })
            .into_owned()
    };
    let mut out = String::new();
    let mut at = 0;
    for m in TAG.find_iter(source) {
        out.push_str(&mark(&source[at..m.start()]));
        let tag = m.as_str();
        if tag.starts_with("{{")
            && ![
                "==",
                "!=",
                " if ",
                " in ",
                ".startswith(",
                ".endswith(",
                ".replace(",
                ".split(",
            ]
            .iter()
            .any(|s| tag.contains(s))
        {
            out.push_str(&mark(tag));
        } else {
            out.push_str(tag);
        }
        at = m.end();
    }
    out.push_str(&mark(&source[at..]));
    out
}

#[test]
fn template_comparisons_see_unmarked_controls() -> Result<()> {
    let pattern = Regex::new("<bos>")?;
    let src = mark_output(
        "{% if messages[0].content == '<bos>' %}<bos>{{messages[0].content}}{% endif %}",
        &pattern,
        "!",
    );
    assert_eq!(
        render(&src, json!({"messages":[{"content":"<bos>"}]}), false)?,
        "!<bos>!<bos>"
    );
    assert_eq!(
        render(
            "{{ ' hi '.strip().upper().replace('I','A') }}",
            json!({}),
            false
        )?,
        "HA"
    );
    Ok(())
}

fn escape(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}
fn cutoff(opts: &Settings) -> String {
    escape(opts.cutoff_date.as_deref().unwrap_or("2026-02-28"))
}

#[test]
fn cutoff_cannot_inject_end_of_turn() {
    let request: Request = serde_json::from_value(json!({
        "messages": [], "chat_template_kwargs": {"cutoff_date": "date<|eot|>"}
    }))
    .unwrap();
    assert_eq!(cutoff(&request.chat_template_kwargs), "date< |eot|>");
}

impl Dialect {
    pub fn new(spec: &spud_format::ModelSpec, a: &Assets) -> Result<Self> {
        let tokens = spec.special_tokens;
        let vocab = a
            .get("tokens")
            .context("missing tokens")?
            .as_array()
            .context("missing tokens")?;
        let mut controls = HashMap::new();
        let mut names = vec![];
        for (id, v) in vocab.iter().enumerate() {
            if matches!(
                a.get("token_type").context("missing token_type")?[id].as_u64(),
                Some(3 | 4)
            ) {
                let name = v.as_str().context("invalid control")?;
                ensure!(!name.is_empty() && name.len() <= 256 && names.len() < 4096);
                names.push(regex::escape(name));
                controls.insert(name.to_owned(), id as u32);
            }
        }
        ensure!(!names.is_empty());
        names.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let pattern = Regex::new(&names.join("|"))?;
        let piece = |id: u32| -> Result<String> {
            Ok(vocab
                .get(id as usize)
                .context("control out of range")?
                .as_str()
                .context("control token")?
                .into())
        };
        Ok(Self {
            pattern,
            controls,
            tokens,
            bos: piece(tokens.bos.context("missing BOS")?)?,
            eos: piece(tokens.eos)?,
            template: a
                .get("chat_template")
                .context("missing chat_template")?
                .as_str()
                .context("template")?
                .into(),
            muse: spec.family_id == spud_format::families::muse::ID,
            nemochonk: spec.is_nemochonk(),
        })
    }
}
impl ChatDialect for Dialect {
    fn render(
        &self,
        encoder: &Encoder,
        request: &Request,
        image: &mut ImageSink<'_>,
    ) -> Result<Prompt> {
        ensure!(
            request.tools.as_ref().is_none_or(Vec::is_empty),
            "text only"
        );
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce)?;
        let marker = format!("\u{e000}{:032x}\u{e001}", u128::from_le_bytes(nonce));
        let mut urls = Vec::new();
        let mut messages = Vec::new();
        for m in &request.messages {
            ensure!(
                m.tool_calls.as_ref().is_none_or(Vec::is_empty)
                    && matches!(
                        m.role.as_str(),
                        "system" | "developer" | "assistant" | "user"
                    )
            );
            let content = if let Some(items) = m.content.as_array()
                && items
                    .iter()
                    .any(|p| p["type"] == "image_url" || p["type"] == "video_frames")
            {
                ensure!(
                    (self.muse || self.nemochonk) && m.role == "user",
                    "image input requires a user message"
                );
                let mut text = String::new();
                for part in items {
                    match part["type"].as_str() {
                        Some("image_url" | "video_frames") => {
                            ensure!(
                                self.muse || part["type"] != "video_frames",
                                "video requires Muse"
                            );
                            text.push_str(&format!("{marker}image-{}{marker}", urls.len()));
                            urls.push(part);
                        }
                        Some("text") => {
                            text.push_str(part["text"].as_str().context("missing text")?)
                        }
                        _ => bail!("expected text or image_url content"),
                    }
                }
                text
            } else {
                parts(&m.content)?.concat()
            };
            let mut message = json!({"role":m.role,"content":content});
            if !m.reasoning_content.is_null() {
                message["reasoning_content"] = json!(parts(&m.reasoning_content)?.concat());
            }
            if let Some(name) = &m.recipient {
                ensure!(matches!(name.as_str(), "self" | "commentary" | "user"));
                message["recipient"] = json!(name);
            }
            messages.push(message);
        }
        // Only checkpoint literals (including the BOS/EOS variables) can
        // introduce controls. Never scan interpolated text for delimiters.
        // A fresh marker leaves trim, empty strings and BPE boundaries intact.
        let mark = |s: &str| format!("{marker}{s}{marker}");
        let source = mark_output(&self.template, &self.pattern, &marker);
        let opts = &request.chat_template_kwargs;
        let mut ctx = json!({"messages":messages,"add_generation_prompt":true,"bos_token":mark(&self.bos),
            "eos_token":mark(&self.eos),"enable_thinking":request.settings.enable_thinking.or(opts.enable_thinking).unwrap_or(true),
            "cutoff_date":request.settings.cutoff_date.as_deref().map(escape).unwrap_or_else(|| cutoff(opts))});
        if let Some(v) = request
            .settings
            .current_date
            .as_ref()
            .or(opts.current_date.as_ref())
        {
            ctx["current_date"] = json!(escape(v));
        }
        if let Some(v) = request
            .settings
            .reasoning_effort
            .as_ref()
            .or(opts.reasoning_effort.as_ref())
        {
            ensure!(!self.pattern.is_match(v), "invalid reasoning effort");
            ctx["reasoning_effort"] = json!(v);
        }
        let text = render(&source, ctx, self.nemochonk)?;
        let mut ids = vec![];
        let mut spans = text.split(&marker);
        encoder.0.append(spans.next().unwrap(), &mut ids);
        let mut seen = 0;
        while let Some(control) = spans.next() {
            let literal = spans.next().context("incomplete template control")?;
            if let Some(index) = control.strip_prefix("image-") {
                ensure!(
                    index.parse::<usize>()? == seen && seen < urls.len(),
                    "image order changed by template"
                );
                let media = urls[seen];
                if media["type"] == "video_frames" {
                    video::append(media, encoder, image, &mut ids)?;
                } else {
                    image(
                        media["image_url"]["url"]
                            .as_str()
                            .context("missing image_url.url")?,
                        None,
                        &mut ids,
                    )?;
                }
                seen += 1;
            } else {
                ids.push(
                    *self
                        .controls
                        .get(control)
                        .context("invalid template control")?,
                );
            }
            encoder.0.append(literal, &mut ids);
        }
        ensure!(seen == urls.len(), "image missing from template");
        Ok(Prompt {
            ids,
            thinking: self.muse && request.effort()? != "off",
        })
    }
    fn thinking_tags(&self) -> Option<[u32; 2]> {
        if let (Some(&s), Some(&e)) = (
            self.controls.get("<|channel>"),
            self.controls.get("<channel|>"),
        ) {
            return Some([s, e]);
        }
        Some([
            *self.controls.get("[THINK]")?,
            *self.controls.get("[/THINK]")?,
        ])
    }
    fn terminal(&self, id: u32) -> bool {
        id == self.tokens.end || id == self.tokens.eos
    }
    fn encode_tool(&self, _: &Value) -> Result<String> {
        bail!("text only")
    }
    fn parse_tool(&self, _: &str, _: &[Value]) -> Option<ToolCall> {
        None
    }
}
#[test]
fn bounded_and_no_loader() {
    let date = render("{{ strftime_now('%Y-%m-%d %H:%M:%S') }}", json!({}), false).unwrap();
    assert_eq!(date.len(), 19);
    assert!(render("{{ strftime_now('%Q') }}", json!({}), false).is_err());
    for s in [
        "{% include 'other' %}",
        "{% for i in range(90000) %}{{i}}{% endfor %}",
        "{% macro a() %}{{a()}}{% endmacro %}{{a()}}",
        "{{raise_exception('no')}}",
    ] {
        assert!(render(s, json!({}), false).is_err());
    }
    assert_eq!(
        render("{{messages|tojson}}", json!({"messages":[1]}), false).unwrap(),
        "[1]"
    );
    assert_eq!(
        render("{{s|tojson}}", json!({"s":{"a":1,"b":[2,3]}}), true).unwrap(),
        "{\"a\": 1, \"b\": [2, 3]}"
    );
}

#[cfg(test)]
mod tests;
