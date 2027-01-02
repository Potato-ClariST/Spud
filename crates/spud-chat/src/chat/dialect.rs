use super::*;
use spud_format::SpecialTokens;
pub type ImageSink<'a> = dyn FnMut(&str, Option<&str>, &mut Vec<u32>) -> Result<()> + 'a;
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}
pub trait ChatDialect: Send + Sync {
    fn render(
        &self,
        encoder: &Encoder,
        request: &Request,
        image: &mut ImageSink<'_>,
    ) -> Result<Prompt>;
    fn thinking_tags(&self) -> Option<[u32; 2]>;
    fn terminal(&self, id: u32) -> bool;
    fn encode_tool(&self, call: &Value) -> Result<String>;
    fn parse_tool(&self, body: &str, tools: &[Value]) -> Option<ToolCall>;
}

pub struct Qwen4Dialect;
impl ChatDialect for Qwen4Dialect {
    fn render(
        &self,
        encoder: &Encoder,
        request: &Request,
        image: &mut ImageSink<'_>,
    ) -> Result<Prompt> {
        encoder.qwen_prompt(request, image)
    }
    fn thinking_tags(&self) -> Option<[u32; 2]> {
        Some([THINK, THINK_END])
    }
    fn terminal(&self, id: u32) -> bool {
        terminal(id)
    }
    fn encode_tool(&self, call: &Value) -> Result<String> {
        call_body(call)
    }
    fn parse_tool(&self, body: &str, tools: &[Value]) -> Option<ToolCall> {
        tool::parse_call(body, tools)
    }
}

pub struct ChatMlDialect(pub SpecialTokens);
impl ChatDialect for ChatMlDialect {
    fn render(
        &self,
        encoder: &Encoder,
        request: &Request,
        _: &mut ImageSink<'_>,
    ) -> Result<Prompt> {
        let mut ids = vec![];
        let put = |text: &str, ids: &mut Vec<u32>| encoder.0.append(text, ids);
        ensure!(
            request.tools.as_ref().is_none_or(Vec::is_empty),
            "dense reference does not generate tools"
        );
        for msg in &request.messages {
            ids.push(self.0.start);
            put(&format!("{}\n", msg.role), &mut ids);
            for text in parts(&msg.content)? {
                put(text, &mut ids);
            }
            for call in msg.tool_calls.iter().flatten() {
                put(&self.encode_tool(call)?, &mut ids);
            }
            ids.push(self.0.end);
            put("\n", &mut ids);
        }
        ids.push(self.0.start);
        put("assistant\n", &mut ids);
        Ok(Prompt {
            ids,
            thinking: false,
        })
    }
    fn thinking_tags(&self) -> Option<[u32; 2]> {
        self.0.think
    }
    fn terminal(&self, id: u32) -> bool {
        id == self.0.eos || id == self.0.end
    }
    fn encode_tool(&self, call: &Value) -> Result<String> {
        let f = call.get("function").unwrap_or(call);
        name(f)?;
        Ok(serde_json::to_string(f)?)
    }
    fn parse_tool(&self, body: &str, tools: &[Value]) -> Option<ToolCall> {
        let f: Value = serde_json::from_str(body).ok()?;
        let key = name(&f).ok()?;
        let args = &f["arguments"];
        if !args.is_object() || !tools.iter().any(|t| t["function"]["name"] == key) {
            return None;
        }
        Some(ToolCall {
            name: key.into(),
            arguments: args.to_string(),
        })
    }
}
