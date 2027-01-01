use super::*;

pub(super) fn spawn(mut command: Command) -> Result<(std::process::Child, OwnedHandle)> {
    let mut child = command
        .env_remove("SPUD_API_KEY")
        .env_remove("SPUD_DESKTOP_KEY")
        .spawn()?;
    let job = bind_worker(&child).inspect_err(|_| {
        let _ = child.kill();
        let _ = child.wait();
    })?;
    Ok((child, job))
}

pub(super) fn launch(
    args: &Options,
    mut command: Command,
    guard: File,
    remember: Option<(&Path, &Value)>,
) -> Result<()> {
    // Allow the first GGUF launch to run the full placement sweep.
    let timeout = if command.get_args().any(|a| a == "--tune-on-start") {
        3600
    } else {
        600
    };
    command.args(["--host", "127.0.0.1", "--port", &args.port.to_string()]);
    let (mut child, _server_job) = spawn(command)?;
    let start = Instant::now();
    loop {
        ensure!(child.try_wait()?.is_none(), "server failed to start");
        if existing(args.port).unwrap_or(false) {
            break;
        }
        if start.elapsed().as_secs() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            bail!("chat startup timed out")
        }
        thread::sleep(Duration::from_millis(250));
    }
    if let Some((last, config)) = remember {
        save(last, config)?;
    }
    drop(guard);
    open(args);
    ensure!(child.wait()?.success(), "server exited with an error");
    Ok(())
}
