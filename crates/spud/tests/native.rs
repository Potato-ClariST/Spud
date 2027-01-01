#![cfg(feature = "hip")]
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{BufRead, BufReader},
    path::PathBuf,
    process::{Child, Command, Stdio},
};

struct Sandbox(PathBuf);
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn sandbox() -> Result<Sandbox> {
    let dir = env::temp_dir().join(format!("Spud native test {:016x}", getrandom::u64()?));
    fs::create_dir(&dir)?;
    Ok(Sandbox(dir))
}
fn spud(dir: &Sandbox) -> Result<Command> {
    let mut c = Command::new(env!("CARGO_BIN_EXE_spud"));
    let paths = env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .filter(|p| !p.join("python.exe").is_file() && !p.join("py.exe").is_file())
        .collect::<Vec<_>>();
    c.env("PATH", env::join_paths(paths)?)
        .env("LOCALAPPDATA", &dir.0)
        .env_remove("SPUD_API_KEY");
    Ok(c)
}

#[test]
#[ignore = "requires a verified MTP SPUD_TEST_MODEL and a live HIP device"]
fn tuning_preflight() -> Result<()> {
    let d = sandbox()?;
    let model = env::var_os("SPUD_TEST_MODEL").context("SPUD_TEST_MODEL")?;
    let path = d.0.join("Spud/locks/v1/default.json");
    fs::create_dir_all(path.parent().unwrap())?;
    let locks = br#"{"gpu_experts":12,"ple_queue_depth":2,"prefill_chunk":128}"#;
    fs::write(&path, locks)?;
    for command in [
        &["plan", "--tune"][..],
        &["bench", "--suite", "tune", "--trust-verified"][..],
    ] {
        let reject = |args: &[&str]| -> Result<Value> {
            let output = spud(&d)?
                .args(command)
                .arg("--model")
                .arg(&model)
                .arg("--json")
                .args(args)
                .output()?;
            ensure!(!output.status.success(), "expected preflight failure");
            let report: Value = serde_json::from_slice(&output.stdout)
                .with_context(|| String::from_utf8_lossy(&output.stderr).into_owned())?;
            assert_eq!(report["fits"], false);
            Ok(report)
        };
        let small = reject(&["--ctx", "128"])?;
        assert_eq!(small["error"], "tuning_context_too_small");
        assert!(small["min_ctx"].as_u64().unwrap() > 128);
        let memory = reject(&[
            "--ctx",
            "262144",
            "--gpu-mib",
            "1",
            "--ple-queue-depth",
            "16",
        ])?;
        assert_eq!(memory["error"], "tuning_memory");
        assert_eq!(memory["ctx"], 262144);
        assert_eq!(memory["kv_k"], "q8");
        assert_eq!(memory["kv_v"], "q8");
        assert_eq!(memory["placement"]["gpu_experts"], 12);
        assert_eq!(memory["placement"]["ple_queue_depth"], 16);
        assert!(memory["placement"]["gpu_deficit"].as_u64().unwrap() > 0);
        assert_eq!(memory["alternatives"], json!([]));
    }
    assert_eq!(fs::read(path)?, locks);
    assert!(!d.0.join("Spud/profiles").exists());
    Ok(())
}
#[test]
fn no_interpreter_required() -> Result<()> {
    let d = sandbox()?;
    for action in ["chat", "optimize", "bench"] {
        ensure!(
            spud(&d)?
                .args([action, "--help"])
                .output()?
                .status
                .success(),
            "{action} failed"
        );
    }
    for command in ["compare", "report"] {
        assert!(
            !spud(&d)?
                .args([command, "--help"])
                .output()?
                .status
                .success()
        );
    }
    assert!(!d.0.join("Spud").exists());
    Ok(())
}
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
#[test]
#[ignore = "needs a verified SPUD_TEST_MODEL, idle HIP GPU and several minutes"]
fn automatic_profile_and_http() -> Result<()> {
    let d = sandbox()?;
    let model = env::var("SPUD_TEST_MODEL")?;
    let common = ["--model", &model, "--environment", "native-test"];
    let mut server = Server(
        spud(&d)?
            .arg("serve")
            .args(common)
            .args(["--trust-verified", "--tune-on-start", "--port", "0"])
            .stderr(Stdio::piped())
            .spawn()?,
    );
    let mut log = BufReader::new(server.0.stderr.take().unwrap()).lines();
    let port = loop {
        let line = log.next().context("worker failed")??;
        eprintln!("{line}");
        if let Some(port) = line.strip_prefix("Serving spud on http://127.0.0.1:") {
            break port.parse::<u16>()?;
        }
    };
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(std::time::Duration::from_secs(120)))
        .build()
        .into();
    let mut reply=agent.post(format!("http://127.0.0.1:{port}/v1/chat/completions")).header("Content-Type","application/json")
        .send(json!({"model":"spud","messages":[{"role":"user","content":"Reply exactly OK."}],"temperature":0,"reasoning_effort":"off","max_tokens":16}).to_string())?;
    let answer: Value = serde_json::from_str(&reply.body_mut().read_to_string()?)?;
    assert!(matches!(
        answer["choices"][0]["message"]["content"]
            .as_str()
            .map(str::trim),
        Some("OK" | "OK.")
    ));
    drop(server);
    let report = spud(&d)?
        .args(["optimize", "--show"])
        .args(common)
        .output()?;
    ensure!(
        report.status.success(),
        "{}",
        String::from_utf8_lossy(&report.stderr)
    );
    let v: Value = serde_json::from_slice(&report.stdout)?;
    ensure!(
        v["profile_status"] == "applied"
            && v["settings"]["ctx"] == 262144
            && v["settings"]["kv_v"] == "q8"
            && v["speculation"] == "mtp-2"
            && v["hardware"]["winner"].is_u64(),
        "missing automatic profile"
    );
    eprintln!("Selected {}", v["settings"]);
    let path = PathBuf::from(v["profile_path"].as_str().unwrap());
    let before = fs::read(&path)?;
    let failed = spud(&d)?
        .arg("optimize")
        .args(common)
        .args(["--suite", "--gpu-mib", "1"])
        .output()?;
    assert!(!failed.status.success());
    assert_eq!(fs::read(path)?, before);
    Ok(())
}
