use super::*;
use std::{
    io::{BufRead, BufReader},
    process::Child,
    sync::mpsc,
    thread,
};

pub fn agent(timeout: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(timeout)))
        .build()
        .into()
}

pub struct Worker {
    child: Child,
    lines: mpsc::Receiver<String>,
    token: String,
    port: u16,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Worker {
    pub fn start(cmd: &mut Command) -> Result<Self> {
        let mut bytes = [0u8; 24];
        getrandom::fill(&mut bytes)?;
        let token = hex::encode(bytes);
        let mut child = cmd
            .args(["--host", "127.0.0.1", "--port", "0"])
            .env("SPUD_API_KEY", &token)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;
        let reader = BufReader::new(child.stderr.take().unwrap());
        let (send, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in reader.lines().map_while(Result::ok) {
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        let mut w = Self {
            child,
            lines,
            token,
            port: 0,
        };
        w.port = w
            .next("Serving spud on http://127.0.0.1:", 600)?
            .trim()
            .parse()?;
        ensure!(w.port != 0, "missing trial port");
        Ok(w)
    }

    fn next(&self, prefix: &str, seconds: u64) -> Result<String> {
        let start = Instant::now();
        let mut last = String::new();
        loop {
            let remaining = Duration::from_secs(seconds).saturating_sub(start.elapsed());
            let line = self
                .lines
                .recv_timeout(remaining)
                .with_context(|| format!("worker stopped or timed out. {last}"))?;
            if let Some(value) = line.strip_prefix(prefix) {
                return Ok(value.to_owned());
            }
            if !line.is_empty() {
                last = line
            }
        }
    }

    pub fn request(&self, body: &Value) -> Result<(Answer, Value)> {
        let start = Instant::now();
        let mut response = agent(600)
            .post(format!(
                "http://127.0.0.1:{}/v1/chat/completions",
                self.port
            ))
            .header("Authorization", format!("Bearer {}", self.token))
            .header("Content-Type", "application/json")
            .send(body.to_string())?;
        ensure!(response.status() == 200, "unexpected HTTP status");
        let answer = parse(BufReader::new(response.body_mut().as_reader()), start)?;
        let metrics: Value = serde_json::from_str(&self.next("Metrics ", 10)?)?;
        let u = &answer.usage;
        ensure!(
            metrics["stream"] == true
                && number(u, "prompt_tokens")? == number(&metrics, "prompt")?
                && number(u, "completion_tokens")? == number(&metrics, "generated")?
                && number(&u["prompt_tokens_details"], "cached_tokens")?
                    == number(&metrics, "cached")?
                && number(&metrics, "min_host_free")? >= number(&metrics, "host_headroom")?,
            "usage or host guard mismatch"
        );
        Ok((answer, metrics))
    }
}

#[derive(Default, Debug)]
pub struct Answer {
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<(String, String)>,
    pub finish: String,
    pub usage: Value,
    pub visible_s: Option<f64>,
}

impl Answer {
    pub fn lookup(&self) -> bool {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Lookup {
            key: String,
        }
        self.finish == "tool_calls"
            && self.calls.len() == 1
            && self.calls[0].0 == "lookup"
            && self.calls[0].1.trim_start().starts_with('{')
            && serde_json::from_str::<Lookup>(&self.calls[0].1).is_ok_and(|v| v.key == "abc")
    }
}

fn parse(reader: impl BufRead, start: Instant) -> Result<Answer> {
    let mut a = Answer::default();
    let mut id = None;
    let mut payload = false;
    for line in reader.lines() {
        let line = line?;
        let Some(s) = line.strip_prefix("data:") else {
            continue;
        };
        if s.trim() == "[DONE]" {
            let p = number(&a.usage, "prompt_tokens")?;
            let n = number(&a.usage, "completion_tokens")?;
            ensure!(
                payload
                    && n > 0
                    && number(&a.usage["prompt_tokens_details"], "cached_tokens")? < p
                    && p.checked_add(n) == a.usage["total_tokens"].as_u64(),
                "invalid stream usage"
            );
            return Ok(a);
        }
        let v: Value = serde_json::from_str(s)?;
        ensure!(
            v.get("error").is_none() && a.usage.is_null(),
            "inference error or duplicate usage"
        );
        let first = id.is_none();
        ensure!(
            v["id"].is_string() && *id.get_or_insert_with(|| v["id"].clone()) == v["id"],
            "stream ID changed"
        );
        if !v["usage"].is_null() {
            ensure!(
                v["choices"] == json!([]) && !a.finish.is_empty(),
                "unexpected usage"
            );
            a.usage = v["usage"].clone();
            continue;
        }
        let c = &v["choices"][0];
        let d = &c["delta"];
        ensure!(
            a.finish.is_empty()
                && v["choices"].as_array().is_some_and(|x| x.len() == 1)
                && c["index"] == 0
                && c.get("finish_reason").is_some(),
            "invalid choice"
        );
        if first {
            ensure!(
                *d == json!({"role":"assistant","content":""}) && c["finish_reason"].is_null(),
                "invalid role"
            );
        } else if let Some(reason) = c["finish_reason"].as_str() {
            ensure!(*d == json!({}) && !reason.is_empty(), "invalid finish");
            a.finish = reason.to_owned();
        } else {
            ensure!(
                c["finish_reason"].is_null() && d.as_object().is_some_and(|x| x.len() == 1),
                "invalid delta"
            );
            payload = true;
            if let Some(text) = d["content"].as_str() {
                a.content.push_str(text)
            } else if let Some(text) = d["reasoning_content"].as_str() {
                a.reasoning.push_str(text)
            } else {
                let calls = d["tool_calls"].as_array().context("unknown delta")?;
                ensure!(!calls.is_empty(), "empty tool delta");
                for part in calls {
                    let i = number(part, "index")? as usize;
                    let f = &part["function"];
                    if i == a.calls.len() {
                        ensure!(
                            part["type"] == "function"
                                && part["id"].as_str().is_some_and(|v| !v.is_empty()),
                            "invalid tool call"
                        );
                        a.calls.push((
                            f["name"].as_str().context("missing tool name")?.into(),
                            String::new(),
                        ));
                    } else {
                        ensure!(
                            i < a.calls.len()
                                && part.get("id").is_none()
                                && f.get("name").is_none(),
                            "invalid tool fragment"
                        )
                    }
                    a.calls[i]
                        .1
                        .push_str(f["arguments"].as_str().context("missing arguments")?);
                }
            }
            if a.visible_s.is_none() && (!a.calls.is_empty() || !a.content.trim().is_empty()) {
                a.visible_s = Some(start.elapsed().as_secs_f64())
            }
        }
    }
    bail!("truncated stream")
}

#[cfg(test)]
mod tests;
