#![cfg(feature = "hip")]
mod common;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpStream},
    process::{Child, Command, Stdio},
    time::Duration,
};
struct Server(Child, SocketAddr);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Server {
    fn start(local: &std::path::Path, args: &[&str]) -> Result<Self> {
        let child = Command::new(env!("CARGO_BIN_EXE_spud"))
            .env("LOCALAPPDATA", local)
            .env_remove("SPUD_API_KEY")
            .env_remove("SPUD_DESKTOP_KEY")
            .args([
                "serve",
                "--port",
                "0",
                "--no-profile",
                "--allow-cpu-reference",
            ])
            .args(args)
            .stderr(Stdio::piped())
            .spawn()?;
        let mut server = Self(child, "127.0.0.1:0".parse()?);
        let stderr = server.0.stderr.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                eprintln!("{line}");
                if line.starts_with("Serving ")
                    && let Some((_, addr)) = line.split_once(" on http://")
                {
                    let _ = tx.send(addr.to_owned());
                }
            }
        });
        server.1 = rx.recv_timeout(Duration::from_secs(180))?.parse()?;
        Ok(server)
    }
    fn http(&self, line: &str, body: &str, code: u16) -> Result<Value> {
        let mut conn = TcpStream::connect_timeout(&self.1, Duration::from_secs(5))?;
        conn.set_read_timeout(Some(Duration::from_secs(180)))?;
        write!(
            conn,
            "{line} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            self.1,
            body.len()
        )?;
        let mut text = String::new();
        conn.read_to_string(&mut text)?;
        ensure!(text.starts_with(&format!("HTTP/1.1 {code} ")), "{text}");
        Ok(serde_json::from_str(
            text.split_once("\r\n\r\n").context("HTTP response")?.1,
        )?)
    }
    fn ask(&self, id: &str, code: u16) -> Result<Value> {
        self.http(
            "POST /v1/chat/completions",
            &json!({"model":id,"temperature":0,"seed":0,"max_tokens":1,
        "messages":[{"role":"user","content":"abc"}]})
            .to_string(),
            code,
        )
    }
    fn status(&self, id: &str) -> Result<bool> {
        self.http(&format!("GET /v1/models/{id}"), "", 200)?["loaded"]
            .as_bool()
            .context("loaded status")
    }
}

#[test]
fn dense_registry_switches_back_and_recovers_from_missing_model() -> Result<()> {
    let root = common::Fixture::new()?;
    let x = root.0.join("one.spud");
    let y = root.0.join("two=alias.spud");
    common::write_model(&x, b'x')?;
    common::write_model(&y, b'y')?;
    let server = Server::start(
        &root.0,
        &[
            "--ctx",
            "128",
            "--register",
            &format!("one={}", x.display()),
            "--register",
            &format!("two={}", y.display()),
        ],
    )?;
    let list = server.http("GET /v1/models", "", 200)?;
    assert_eq!(list["data"].as_array().unwrap().len(), 2);
    assert!(server.status("one")? && !server.status("two")?);
    server.http("GET /v1/models/missing", "", 404)?;
    server.ask("missing", 400)?;
    for (id, expected) in [("one", "x"), ("two", "y"), ("one", "x")] {
        let reply = server.ask(id, 200)?;
        assert_eq!(reply["model"], id);
        assert_eq!(reply["choices"][0]["message"]["content"], expected);
        assert!(server.status(id)?);
    }
    let original = std::fs::read(&y)?;
    let mut damaged = original.clone();
    damaged[4096] ^= 1;
    std::fs::write(&y, damaged)?;
    server.ask("two", 503)?;
    assert!(server.status("one")? && !server.status("two")?);
    std::fs::remove_file(&y)?;
    server.ask("two", 503)?;
    assert!(server.status("one")? && !server.status("two")?);
    server.ask("one", 200)?;
    // Same geometry and tokenizer, different weights. Identity must be pinned.
    common::write_model(&y, b'z')?;
    server.ask("two", 503)?;
    assert!(server.status("one")? && !server.status("two")?);
    server.ask("one", 200)?;
    std::fs::write(&y, original)?;
    assert_eq!(
        server.ask("two", 200)?["choices"][0]["message"]["content"],
        "y"
    );
    Ok(())
}

#[test]
#[ignore = "requires verified SPUD_TEST_MODEL, gfx1201 and exclusive GPU"]
fn device_hot_swap_preserves_qwen_and_discards_prefix() -> Result<()> {
    let root = common::Fixture::new()?;
    let path = root.0.join("tiny.spud");
    common::write_model(&path, b'x')?;
    let model = std::env::var("SPUD_TEST_MODEL")?;
    let digest = spud_reference::Pack::open(std::path::Path::new(&model), false)?.directory_digest;
    let history = root.0.join("Spud/expert-history/v1");
    std::fs::create_dir_all(&history)?;
    let marker = history.join(format!("{}.counts", hex::encode(digest)));
    std::fs::write(&marker, b"old")?;
    let server = Server::start(
        &root.0,
        &[
            "--clear-expert-history",
            "--model",
            &model,
            "--model-id",
            "qwen",
            "--register",
            &format!("tiny={}", path.display()),
            "--ctx",
            "4096",
            "--trust-verified",
            "--gpu-experts",
            "2500",
            "--device-routing",
            "--fused-decode",
            "--packed-kv",
            "--stream-experts",
            "--mtp-2",
        ],
    )?;
    assert!(!marker.exists());
    std::fs::write(&marker, b"new")?;
    let a = server.ask("qwen", 200)?;
    // Bad secondary registrations cannot invalidate the live primary cache.
    let backup = path.with_extension("bak");
    std::fs::rename(&path, &backup)?;
    server.ask("tiny", 503)?;
    assert!(server.status("qwen")?);
    let retry = server.ask("qwen", 200)?;
    assert!(
        retry["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    std::fs::rename(backup, &path)?;
    assert_eq!(
        server.ask("tiny", 200)?["choices"][0]["message"]["content"],
        "x"
    );
    assert!(!server.status("qwen")?);
    let b = server.ask("qwen", 200)?;
    assert_eq!(std::fs::read(marker)?, b"new");
    assert_eq!(a["choices"], b["choices"]);
    assert_eq!(b["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    Ok(())
}

#[test]
fn cpu_reference_needs_explicit_permission() -> Result<()> {
    let root = common::Fixture::new()?;
    let path = root.0.join("reference.spud");
    common::write_model(&path, b'x')?;
    let result = Command::new(env!("CARGO_BIN_EXE_spud"))
        .env_remove("SPUD_API_KEY")
        .env_remove("SPUD_DESKTOP_KEY")
        .args(["serve", "--port", "0", "--model"])
        .arg(path)
        .output()?;
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("--allow-cpu-reference"));
    Ok(())
}

#[test]
fn duplicate_registration_is_rejected_before_loading() -> Result<()> {
    let root = common::Fixture::new()?;
    let x = root.0.join("dup.spud");
    common::write_model(&x, b'x')?;
    let arg = format!("one={}", x.display());
    let bad = Command::new(env!("CARGO_BIN_EXE_spud"))
        .env_remove("SPUD_API_KEY")
        .env_remove("SPUD_DESKTOP_KEY")
        .args([
            "serve",
            "--port",
            "0",
            "--allow-cpu-reference",
            "--register",
            &arg,
            "--register",
            &arg,
        ])
        .output()?;
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("duplicate model id"));
    Ok(())
}

#[test]
fn both_registration_forms_reject_unroutable_ids() -> Result<()> {
    for id in ["a/b", " \t", "x\ny", "  "] {
        for args in [
            vec![
                "--model".into(),
                "ignored".into(),
                "--model-id".into(),
                id.to_owned(),
            ],
            vec!["--register".into(), format!("{id}=ignored")],
        ] {
            let out = Command::new(env!("CARGO_BIN_EXE_spud"))
                .env_remove("SPUD_API_KEY")
                .env_remove("SPUD_DESKTOP_KEY")
                .args(["serve", "--port", "0"])
                .args(args)
                .output()?;
            assert!(!out.status.success());
            assert!(String::from_utf8_lossy(&out.stderr).contains("invalid model id"));
        }
    }
    Ok(())
}

/// Use throwaway names on the same volume. No writes to the linked
/// checkpoints, including when simulating damage or a replaced shard.
#[test]
#[ignore = "requires two matched sets of Qwen4 shards, a Q8_0 PLE and same-volume TEMP"]
fn gguf_preflight_protects_resident_on_missing_corrupt_or_replaced_input() -> Result<()> {
    use std::{env, fs, path::PathBuf};
    let root = common::Fixture::new()?;
    let resident = root.0.join("active.spud");
    common::write_model(&resident, b'x')?;
    let candidate = root.0.join("candidate-00001-of-00002.gguf");
    let tail = root.0.join("candidate-00002-of-00002.gguf");
    let pages = candidate.with_extension("spudple");
    let original = PathBuf::from(env::var("SPUD_TEST_GGUF")?);
    let replacement = PathBuf::from(env::var("SPUD_TEST_REPLACEMENT")?);
    let name = original.file_name().unwrap().to_str().unwrap();
    ensure!(name.ends_with("-00001-of-00002.gguf"));
    fs::hard_link(&original, &candidate)?;
    fs::hard_link(
        original.with_file_name(name.replace("-00001-of-", "-00002-of-")),
        &tail,
    )?;
    fs::hard_link(env::var("SPUD_TEST_PLE")?, &pages)?;
    let server = Server::start(
        &root.0,
        &[
            "--ctx",
            "128",
            "--trust-verified",
            "--register",
            &format!("one={}", resident.display()),
            "--register",
            &format!("two={}", candidate.display()),
        ],
    )?;
    let protected = || -> Result<()> {
        server.ask("two", 503)?;
        ensure!(server.status("one")? && !server.status("two")?);
        ensure!(server.ask("one", 200)?["choices"][0]["message"]["content"] == "x");
        Ok(())
    };
    let spare = tail.with_extension("saved");
    fs::rename(&tail, &spare)?;
    protected()?;
    fs::File::create_new(&tail)?.write_all(b"GGUF")?;
    protected()?;
    fs::remove_file(&tail)?;
    fs::rename(spare, &tail)?;
    let receipt = pages.with_extension("spudple.json");
    let invalid = "0".repeat(64);
    fs::File::create_new(&receipt)?.write_all(&serde_json::to_vec(
        &json!({"source":invalid,"tensor":invalid,"pages":invalid}),
    )?)?;
    protected()?;
    fs::remove_file(receipt)?;
    fs::remove_file(&candidate)?;
    fs::hard_link(replacement, &candidate)?;
    protected()?;
    Ok(())
}

// Dense workers have no profile that could bring rolling placement.
#[test]
fn decode_promotion_needs_rolling_or_a_model_with_profiles() -> Result<()> {
    let root = common::Fixture::new()?;
    let models = ["one", "two"].map(|id| (id, root.0.join(format!("{id}.spud"))));
    for ((_, path), byte) in models.iter().zip(*b"xy") {
        common::write_model(path, byte)?;
    }
    let register = models
        .iter()
        .map(|(id, path)| format!("--register={id}={}", path.display()))
        .collect::<Vec<_>>();
    // The first diagnostic or announcement of a command. The guard stops a
    // server that should not have started.
    let first = |args: &[&str]| -> Result<String> {
        let child = Command::new(env!("CARGO_BIN_EXE_spud"))
            .env("LOCALAPPDATA", &root.0)
            .env_remove("SPUD_API_KEY")
            .env_remove("SPUD_DESKTOP_KEY")
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut child = Server(child, "127.0.0.1:0".parse()?);
        let log = BufReader::new(child.0.stderr.take().unwrap());
        log.lines()
            .map_while(Result::ok)
            .find(|l| l.starts_with("Error: ") || l.starts_with("Serving "))
            .context("no diagnostic")
    };
    let missing = "Error: --decode-promote requires --rolling-experts or a tuned profile";
    let serve = [
        "serve",
        "--port",
        "0",
        "--ctx",
        "128",
        "--allow-cpu-reference",
    ];
    for profiles in [&[][..], &["--no-profile"]] {
        for models in [&register[..1], &register[..]] {
            let run = |flag| {
                let args = serve.iter().chain(profiles).copied();
                let args = args.chain(models.iter().map(String::as_str)).chain([flag]);
                first(&args.collect::<Vec<_>>())
            };
            assert_eq!(run("--decode-promote")?, missing);
            assert!(run("--decode-promote=false")?.starts_with("Serving "));
        }
    }
    // Once no profile can apply, no command opens the model first.
    let bench = ["bench", "--suite", "acceptance", "--greedy-control"];
    for command in [&serve[..], &bench] {
        for manual in [
            &["--no-profile"][..],
            &["--stream-experts"],
            &["--fp32-scan"],
            &["--kv-v", "q8"],
        ] {
            let absent = ["--model", "absent.spud", "--decode-promote"];
            let error = first(&[command, manual, &absent].concat())?;
            assert_eq!(error, missing, "{command:?} {manual:?}");
        }
        let absent = ["--model", "absent.spud", "--decode-promote"];
        let error = first(&[command, &absent].concat())?;
        assert_ne!(error, missing, "a profile may still apply");
    }
    Ok(())
}
