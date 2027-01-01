//! Collect tool-free OpenCode envelopes from a disposable local project.
//! No real prompt or inference request is sent to the client.
use super::*;
use axum::{Json, Router, routing::post};
use std::{sync::mpsc, thread, time::Duration};
const MARKER: &str = "SPUD_SYNTHETIC_REQUEST_TEXT";

fn capture(cli: &Path, ctx: u64, effort: &str) -> Result<Value> {
    let dir = env::temp_dir().join(format!("spud-envelope-{:016x}", getrandom::u64()?));
    fs::create_dir(&dir)?;
    let root = Scratch(dir);
    let work = root.0.join("workspace");
    fs::create_dir(&work)?;
    let mut command = Command::new(cli);
    command
        .current_dir(&work)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for key in [
        "SystemRoot",
        "WINDIR",
        "COMSPEC",
        "PATH",
        "PATHEXT",
        "TEMP",
        "TMP",
        "ProgramFiles",
        "ProgramFiles(x86)",
    ] {
        if let Some(v) = env::var_os(key) {
            command.env(key, v);
        }
    }
    for key in [
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
    ] {
        let p = root.0.join(key);
        fs::create_dir(&p)?;
        command.env(key, p);
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let url = format!("http://{}/v1", listener.local_addr()?);
    let config = root.0.join("XDG_CONFIG_HOME/opencode");
    fs::create_dir(&config)?;
    let model = json!({"name":"Spud","limit":{"output":4095,"context":ctx},"compatibility":{"reasoningField":"reasoning_content"},
        "capabilities":{"reasoning":{"supported":true,"effort":["off","low","high","xhigh"]}}});
    fs::write(config.join("opencode.json"),json!({"providers":{"spud":{"package":"@opencode/ai/providers/openai-compatible","name":"Spud",
        "settings":{"baseURL":url},"models":{"spud":model}}},"autoupdate":false,"permissions":[{"effect":"deny","resource":"*","action":"*"}]}).to_string())?;
    let (tx, rx) = mpsc::channel();
    let router=Router::new().route("/v1/chat/completions",post(move|Json(v):Json<Value>|async move{
        if v["max_tokens"]==4095 || v["max_completion_tokens"]==4095{let _=tx.send(v);}
        let mut s=String::new();
        for (d,f) in [(json!({"role":"assistant","content":"OK"}),Value::Null),(json!({}),json!("stop"))]{
            s+=&format!("data: {}\n\n",json!({"id":"fixture","model":"spud","created":1,"object":"chat.completion.chunk","choices":[{"index":0,"delta":d,"finish_reason":f}]}));
        }
        ([("content-type","text/event-stream")],s+"data: [DONE]\n\n")
    }));
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let (end, stop) = tokio::sync::oneshot::channel();
    let server = thread::spawn(move || {
        rt.block_on(async move {
            let socket = tokio::net::TcpListener::from_std(listener)?;
            axum::serve(socket, router)
                .with_graceful_shutdown(async {
                    let _ = stop.await;
                })
                .await
        })
    });
    let mut child = command
        .env("OPENCODE_DISABLE_AUTOUPDATE", "1")
        .args([
            "--standalone",
            "run",
            "-m",
            &format!("spud/spud#{effort}"),
            "--format",
            "json",
            MARKER,
        ])
        .spawn()?;
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed().as_secs() > 60 {
            let _ = child.kill();
            let _ = child.wait();
            bail!("OpenCode fixture timed out")
        }
        thread::sleep(Duration::from_millis(50));
    };
    let _ = end.send(());
    server
        .join()
        .map_err(|_| anyhow::anyhow!("capture failed"))??;
    let mut bodies = rx.try_iter();
    let b = bodies.next().context("no OpenCode main request")?;
    ensure!(
        status.success()
            && bodies.next().is_none()
            && b["model"] == "spud"
            && b["stream"] == true
            && (b["tools"].is_null() || b["tools"] == json!([]))
            && b["messages"]
                .as_array()
                .and_then(|a| a.last())
                .is_some_and(|m| m["role"] == "user" && m["content"] == MARKER),
        "invalid OpenCode envelope"
    );
    Ok(b)
}

pub(super) fn wrap(cli: &Path, ctx: u64, rows: &mut [(String, Value)]) -> Result<()> {
    let cli = cli.canonicalize()?;
    for effort in ["off", "high"] {
        let mut template = None;
        for (_, b) in rows
            .iter_mut()
            .filter(|(_, b)| b["reasoning_effort"] == effort)
        {
            if template.is_none() {
                template = Some(capture(&cli, ctx, effort)?)
            }
            let mut t = template.clone().unwrap();
            t["messages"].as_array_mut().unwrap().last_mut().unwrap()["content"] =
                b["messages"][0]["content"].clone();
            t["stream_options"]["include_usage"] = true.into();
            *b = t;
        }
    }
    Ok(())
}
