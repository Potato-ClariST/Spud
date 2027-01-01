//! Only actual delimiter IDs change channels. Hold incomplete UTF-8, possible
//! stop prefixes and incomplete tool bodies until they can be classified.
use crate::chat::{CALL, CALL_END, THINK, THINK_END};
use serde_json::Value;
#[cfg(test)]
use serde_json::json;

#[derive(Debug, PartialEq)]
pub(super) enum Delta {
    Reasoning(String),
    Text(String),
    Call { name: String, arguments: String },
}

fn parse_call(body: &str, tools: &[Value]) -> Option<Delta> {
    use crate::chat::{ChatDialect, Qwen4Dialect};
    let call = Qwen4Dialect.parse_tool(body, tools)?;
    Some(Delta::Call {
        name: call.name,
        arguments: call.arguments,
    })
}

#[derive(Default)]
pub(super) struct Parser {
    pub thinking: bool,
    pub stopped: bool,
    pub stops: Vec<String>,
    pending: Vec<u8>,
    call: Option<Vec<u8>>,
}

impl Parser {
    pub fn new(thinking: bool, stops: Vec<String>) -> Self {
        Self {
            thinking,
            stops,
            ..Self::default()
        }
    }

    fn flush(&mut self, final_piece: bool, out: &mut Vec<Delta>) {
        let mut end = self.pending.len();
        if !self.thinking {
            for stop in &self.stops {
                let stop = stop.as_bytes();
                if let Some(index) = self.pending.windows(stop.len()).position(|w| w == stop) {
                    end = end.min(index);
                    self.stopped = true;
                }
            }
            if !final_piece && !self.stopped {
                for stop in &self.stops {
                    let stop = stop.as_bytes();
                    let limit = self.pending.len().min(stop.len() - 1);
                    if let Some(n) = (1..=limit)
                        .rev()
                        .find(|&n| self.pending.ends_with(&stop[..n]))
                    {
                        end = end.min(self.pending.len() - n);
                    }
                }
            }
        }
        if !final_piece
            && !self.stopped
            && let Some(chunk) = self.pending[..end].utf8_chunks().last()
        {
            let tail = chunk.invalid();
            if std::str::from_utf8(tail).is_err_and(|e| e.error_len().is_none()) {
                end -= tail.len();
            }
        }
        if end > 0 {
            let text = String::from_utf8_lossy(&self.pending[..end]).into_owned();
            self.pending.drain(..end);
            out.push(if self.thinking {
                Delta::Reasoning(text)
            } else {
                Delta::Text(text)
            });
        }
        if self.stopped {
            self.pending.clear();
        }
    }

    pub fn text(&mut self, bytes: &[u8]) -> Vec<Delta> {
        let mut out = vec![];
        self.pending.extend_from_slice(bytes);
        self.flush(false, &mut out);
        out
    }

    pub fn push(&mut self, id: u32, bytes: &[u8], tools: &[Value]) -> Vec<Delta> {
        let mut out = vec![];
        if let Some(call) = &mut self.call {
            if id != CALL_END {
                call.extend_from_slice(bytes);
            } else {
                let body = self.call.take().unwrap();
                if let Some(delta) = std::str::from_utf8(&body)
                    .ok()
                    .and_then(|s| parse_call(s, tools))
                {
                    out.push(delta);
                } else {
                    self.pending.extend_from_slice(b"<tool_call>");
                    self.pending.extend(body);
                    self.pending.extend_from_slice(bytes);
                    self.flush(false, &mut out);
                }
            }
        } else if id == THINK_END && self.thinking {
            self.flush(true, &mut out);
            self.thinking = false;
        } else if id == THINK && !self.thinking {
            self.flush(true, &mut out);
            self.thinking = true;
        } else if id == CALL && !self.thinking && !tools.is_empty() {
            self.flush(true, &mut out);
            self.call = Some(vec![]);
        } else {
            self.pending.extend_from_slice(bytes);
            self.flush(false, &mut out);
        }
        out
    }

    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = vec![];
        if let Some(body) = self.call.take() {
            self.pending.extend_from_slice(b"<tool_call>");
            self.pending.extend(body);
        }
        self.flush(true, &mut out);
        out
    }
}

#[cfg(test)]
mod tests;
