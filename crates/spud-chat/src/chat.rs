// SPDX-License-Identifier: Apache-2.0
// Copyright Qwen. Basalt adaptation Copyright (c) 2026 Jesús Gulfo (MIT).
// Modified by the Spud contributors for Rust text encoding with image placeholders. See THIRD_PARTY.md.
//! Text-only Rust adaptation of Qwen's Apache-2.0 encoding_qwen4.py
//! (Basalt's qwen4_encoding.py, see THIRD_PARTY.md). No pack code runs here.
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, ser::Formatter};
use spud_format::graph::Assets;
use std::{collections::HashMap, fmt::Write, io};

pub const END: u32 = 248044;
pub const START: u32 = 248045;
pub const IM_END: u32 = 248046;
pub const CALL: u32 = 248058;
pub const CALL_END: u32 = 248059;
pub const THINK: u32 = 248068;
pub const THINK_END: u32 = 248069;

pub fn is_text_token(id: u32) -> bool {
    matches!(id, 0..=IM_END | CALL..=THINK_END)
}

pub fn terminal(id: u32) -> bool {
    matches!(id, END | IM_END)
}

#[derive(Deserialize, Default)]
struct Settings {
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    preserve_thinking: Option<bool>,
    current_date: Option<String>,
    cutoff_date: Option<String>,
}

#[derive(Deserialize)]
pub struct Request {
    messages: Vec<Message>,
    pub tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    #[serde(flatten)]
    settings: Settings,
    #[serde(default)]
    chat_template_kwargs: Settings,
}

#[derive(Deserialize)]
struct Message {
    role: String,
    recipient: Option<String>,
    #[serde(default)]
    content: Value,
    #[serde(default, alias = "reasoning")]
    reasoning_content: Value,
    tool_calls: Option<Vec<Value>>,
    tool_call_id: Option<String>,
    id: Option<String>,
}

impl Request {
    fn effort(&self) -> Result<&str> {
        let a = &self.settings;
        let b = &self.chat_template_kwargs;
        let enabled = a.enable_thinking.or(b.enable_thinking);
        let level = a
            .reasoning_effort
            .as_deref()
            .or(b.reasoning_effort.as_deref());
        let effort = match level {
            None if enabled == Some(false) => "off",
            Some("none" | "off") => "off",
            Some("low") => "low",
            None | Some("medium" | "high") => "high",
            Some("xhigh" | "max") => "xhigh",
            _ => bail!("unsupported reasoning_effort"),
        };
        ensure!(
            enabled.is_none_or(|on| on == (effort != "off")),
            "conflicting thinking settings"
        );
        Ok(effort)
    }

    // Validate request structure without loading a tokenizer or model.
    pub fn validate_messages(&self) -> Result<()> {
        ensure!(!self.messages.is_empty(), "messages must be nonempty");
        for m in &self.messages {
            ensure!(
                matches!(
                    m.role.as_str(),
                    "user" | "assistant" | "system" | "developer" | "tool"
                ),
                "unsupported message role"
            );
            if let Some(items) = m.content.as_array() {
                for item in items {
                    match item["type"].as_str() {
                        Some("video_frames") if m.role == "user" => ensure!(
                            item["frames"]
                                .as_array()
                                .is_some_and(|f| (1..=600).contains(&f.len())
                                    && f.iter().all(serde_json::Value::is_string)),
                            "video_frames requires 1 to 600 frame data URLs"
                        ),
                        Some("image_url") if m.role == "user" => ensure!(
                            item["image_url"]["url"]
                                .as_str()
                                .is_some_and(|s| !s.is_empty()),
                            "invalid image URL"
                        ),
                        Some("text") => ensure!(item["text"].is_string(), "missing text"),
                        _ => ensure!(item.is_string(), "unsupported content part"),
                    }
                }
            } else {
                ensure!(
                    m.content.is_string() || m.content.is_null(),
                    "expected text or content parts"
                );
            }
            parts(&m.reasoning_content)?;
        }
        Ok(())
    }

    pub fn validate_choice(&self) -> Result<Option<&str>> {
        self.effort()?;
        for tool in self.tools.iter().flatten() {
            ensure!(
                tool.is_object() && tool.get("type").is_none_or(|ty| ty == "function"),
                "expected function tool"
            );
            name(tool.get("function").unwrap_or(tool))?;
        }
        match &self.tool_choice {
            None => Ok(None),
            Some(Value::String(mode)) if matches!(mode.as_str(), "auto" | "none") => Ok(None),
            Some(obj) if obj["type"] == "function" => {
                let selected = name(&obj["function"])?;
                ensure!(
                    self.tools
                        .iter()
                        .flatten()
                        .filter(|tool| tool.get("function").unwrap_or(tool)["name"] == selected)
                        .count()
                        == 1,
                    "tool_choice must identify one supplied function"
                );
                Ok(Some(selected))
            }
            _ => bail!("unsupported tool_choice"),
        }
    }

    pub fn preserves_reasoning(&self) -> bool {
        self.settings
            .preserve_thinking
            .or(self.chat_template_kwargs.preserve_thinking)
            .unwrap_or(true)
    }

    fn normalize(&mut self) -> Result<()> {
        ensure!(!self.messages.is_empty(), "messages must be nonempty");
        let selected = self.validate_choice()?.map(str::to_owned);
        if self.tool_choice.as_ref().is_some_and(|v| v == "none") {
            self.tools = None;
        }
        for tool in self.tools.iter_mut().flatten() {
            ensure!(
                tool.is_object() && tool.get("type").is_none_or(|t| t == "function"),
                "expected function tool"
            );
            if tool.get("type").is_none() {
                let function = tool
                    .get_mut("function")
                    .map(Value::take)
                    .unwrap_or_else(|| tool.take());
                *tool = json!({"type":"function", "function":function});
            }
            name(&tool["function"])?;
        }
        if let Some(selected) = selected {
            self.tools
                .as_mut()
                .unwrap()
                .retain(|tool| tool["function"]["name"] == selected);
        }
        let mut calls = HashMap::new();
        for run in self.messages.chunk_by_mut(|a, b| a.role == b.role) {
            match run[0].role.as_str() {
                "assistant" => {
                    calls.clear();
                    for (i, call) in run.last().unwrap().tool_calls.iter().flatten().enumerate() {
                        if let Some(id) = call["id"].as_str() {
                            calls.entry(id.to_owned()).or_insert(i);
                        }
                    }
                }
                "tool" => {
                    let position = |m: &Message| {
                        m.tool_call_id
                            .as_ref()
                            .or(m.id.as_ref())
                            .and_then(|id| calls.get(id))
                            .copied()
                    };
                    if run.iter().all(|m| position(m).is_some()) {
                        run.sort_by_key(position);
                    }
                }
                "developer" => {
                    for m in run {
                        m.role = "system".into();
                    }
                }
                "system" | "user" => (),
                _ => bail!("unsupported message role"),
            }
        }
        Ok(())
    }
}

fn name(function: &Value) -> Result<&str> {
    function["name"]
        .as_str()
        .filter(|s| {
            (1..=64).contains(&s.len())
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
        })
        .context("invalid function name")
}

// Match json.dumps(ensure_ascii=False), including schema order and separators.
struct Spaced;
impl Formatter for Spaced {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first { Ok(()) } else { out.write_all(b", ") }
    }
    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        out: &mut W,
        first: bool,
    ) -> io::Result<()> {
        self.begin_array_value(out, first)
    }
    fn begin_object_value<W: ?Sized + io::Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }
}
fn as_text(v: &Value) -> Result<String> {
    if let Some(s) = v.as_str() {
        return Ok(s.into());
    }
    let mut out = vec![];
    v.serialize(&mut serde_json::Serializer::with_formatter(
        &mut out, Spaced,
    ))?;
    Ok(String::from_utf8(out)?)
}

fn parts(v: &Value) -> Result<Vec<&str>> {
    match v {
        Value::Null => Ok(vec![]),
        Value::String(s) => Ok(vec![s]),
        Value::Array(parts) => parts
            .iter()
            .map(|p| {
                if let Some(s) = p.as_str() {
                    return Ok(s);
                }
                ensure!(p["type"] == "text", "only text content parts are supported");
                p["text"].as_str().context("missing text")
            })
            .collect(),
        _ => bail!("expected text or an array of text parts"),
    }
}

fn call_body(call: &Value) -> Result<String> {
    let function = call.get("function").unwrap_or(call);
    let mut body = format!("<function={}>\n", name(function)?);
    let decoded;
    let args = match &function["arguments"] {
        Value::Null => None,
        Value::String(s) if s.trim().is_empty() => None,
        Value::String(s) => {
            decoded = serde_json::from_str::<Value>(s).context("invalid JSON arguments")?;
            Some(&decoded)
        }
        v => Some(v),
    };
    if let Some(args) = args {
        let objects = args
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(std::slice::from_ref(args));
        for object in objects {
            for (k, v) in object.as_object().context("expected object arguments")? {
                writeln!(body, "<parameter={k}>\n{}\n</parameter>", as_text(v)?)?;
            }
        }
    }
    body.push_str("</function>\n");
    Ok(body)
}

mod dialect;
mod media;
mod template;
mod tool;
pub use dialect::{ChatDialect, ChatMlDialect, Qwen4Dialect, ToolCall};
pub struct Encoder(Tokenizer, Box<dyn ChatDialect>);
pub struct Prompt {
    pub ids: Vec<u32>,
    pub thinking: bool,
}

impl Encoder {
    pub fn new(assets: &Assets) -> Result<Self> {
        for (id, literal) in [
            (END, "<|endoftext|>"),
            (START, "<|im_start|>"),
            (IM_END, "<|im_end|>"),
            (CALL, "<tool_call>"),
            (CALL_END, "</tool_call>"),
            (THINK, "<think>"),
            (THINK_END, "</think>"),
        ] {
            ensure!(
                assets.get("tokens").context("missing tokens")?[id as usize] == literal,
                "unexpected Qwen4 control {id}"
            );
        }
        Ok(Self(Tokenizer::new(assets)?, Box::new(Qwen4Dialect)))
    }

    pub fn for_model(spec: &spud_format::ModelSpec, assets: &Assets) -> Result<Self> {
        if spec.is_qwen4() {
            return Self::new(assets);
        }
        if spec.dense_rules.is_some() || spec.is_nemochonk() {
            return Ok(Self(
                Tokenizer::new(assets)?,
                Box::new(template::Dialect::new(spec, assets)?),
            ));
        }
        ensure!(
            spec.family_id == spud_format::families::dense::ID,
            "unsupported chat family"
        );
        Ok(Self(
            Tokenizer::new(assets)?,
            Box::new(ChatMlDialect(spec.special_tokens)),
        ))
    }
    pub fn dialect(&self) -> &dyn ChatDialect {
        self.1.as_ref()
    }
    pub fn encode(&self, request: &mut Request) -> Result<Prompt> {
        self.encode_with(request, |_, _| bail!("image input requires vision serving"))
    }

    fn qwen_prompt(&self, request: &Request, image: &mut dialect::ImageSink<'_>) -> Result<Prompt> {
        let effort = request.effort()?;
        let thinking = effort != "off";
        let mut out = vec![START];
        let text = |s: &str, ids: &mut Vec<u32>| self.0.append(s, ids);
        text("system\n", &mut out);
        text(&format!("Reasoning effort is set to {effort}."), &mut out);
        if let Some(tools) = request.tools.as_ref().filter(|t| !t.is_empty()) {
            text("\n\n", &mut out);
            text(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
                &mut out,
            );
            for tool in tools {
                text(&as_text(tool)?, &mut out);
                text("\n", &mut out);
            }
            text(
                "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
                &mut out,
            );
            out.push(CALL);
            text("\n", &mut out);
            text(
                "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
                &mut out,
            );
            out.push(CALL_END);
            if let Some(selected) = request.validate_choice()? {
                text(
                    &format!("\nYou must call the function {selected}."),
                    &mut out,
                );
            }
        }
        out.push(IM_END);
        text("\n", &mut out);
        let preserve = request.preserves_reasoning();
        let last_user = request
            .messages
            .iter()
            .rposition(|m| m.role == "user")
            .unwrap_or(0);
        for (i, m) in request.messages.iter().enumerate() {
            out.push(START);
            text(&format!("{}\n", m.role), &mut out);
            let mut content = if m.role == "user"
                && let Some(items) = m.content.as_array()
            {
                for part in items {
                    if part["type"] == "image_url" {
                        image(
                            part["image_url"]["url"]
                                .as_str()
                                .context("missing image_url.url")?,
                            None,
                            &mut out,
                        )?;
                    } else if let Some(s) = part.as_str() {
                        text(s, &mut out);
                    } else {
                        ensure!(part["type"] == "text", "expected text or image_url content");
                        text(part["text"].as_str().context("missing text")?, &mut out);
                    }
                }
                vec![]
            } else {
                parts(&m.content)?
            };
            if m.role == "assistant" {
                out.push(THINK);
                if preserve || i >= last_user {
                    text(parts(&m.reasoning_content)?.concat().trim(), &mut out);
                }
                out.push(THINK_END);
                for s in &mut content {
                    *s = s.trim_start();
                    if !s.is_empty() {
                        break;
                    }
                }
                for s in content.iter_mut().rev() {
                    *s = s.trim_end();
                    if !s.is_empty() {
                        break;
                    }
                }
            }
            for part in content {
                text(part, &mut out);
            }
            if m.role == "assistant" {
                for call in m.tool_calls.iter().flatten() {
                    out.push(CALL);
                    text("\n", &mut out);
                    text(&self.1.encode_tool(call)?, &mut out);
                    out.push(CALL_END);
                }
            } else if m.role == "tool" {
                text("\n", &mut out);
            }
            out.push(IM_END);
            text("\n", &mut out);
        }
        out.push(START);
        text("assistant\n", &mut out);
        out.push(THINK);
        if !thinking {
            out.push(THINK_END);
        }
        Ok(Prompt { ids: out, thinking })
    }
}

#[cfg(test)]
mod tests;
