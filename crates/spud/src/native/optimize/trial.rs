//! Supervise the isolated tuning child. Only an optional comparison can
//! time out after a complete, independently validated placement is available.
use super::*;
use std::{
    io::{BufRead, BufReader},
    process::Stdio,
    sync::mpsc::{self, Receiver, RecvTimeoutError},
};

fn read_report(
    lines: &Receiver<std::io::Result<String>>,
    minimum: Duration,
) -> Result<(Value, bool)> {
    let mut saved = None;
    let mut timeout = minimum;
    loop {
        let line = if saved.is_some() {
            match lines.recv_timeout(timeout) {
                Ok(line) => line?,
                Err(RecvTimeoutError::Timeout) => {
                    let mut report: Value = saved.take().unwrap();
                    report["lookup_timeout_s"] = timeout.as_secs().into();
                    return Ok((report, true));
                }
                Err(RecvTimeoutError::Disconnected) => bail!("tuning worker exited during lookup"),
            }
        } else {
            lines
                .recv()
                .context("tuning worker exited without a report")??
        };
        if let Some(raw) = line.strip_prefix("@placement ") {
            let report: Value = serde_json::from_str(raw)?;
            let best = number(&report, "winner")? as usize;
            let seconds = positive(&report["results"][best], "score_s")?;
            timeout = minimum.max(Duration::try_from_secs_f64(seconds * 3.)?);
            saved = Some(report);
        } else if line != "@sample" {
            return Ok((serde_json::from_str(&line)?, false));
        }
    }
}

pub(super) fn report(c: &mut Command) -> Result<Value> {
    let mut child = c
        .env("SPUD_TUNE_CHECKPOINT", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    if let Some(status) = child.try_wait()? {
        ensure!(status.success(), "tuning worker failed at startup");
        return Ok(serde_json::from_reader(child.stdout.take().unwrap())?);
    }
    let _job = super::super::chat::bind_worker(&child).inspect_err(|_| {
        let _ = child.kill();
        let _ = child.wait();
    })?;
    let reader = BufReader::new(child.stdout.take().unwrap());
    let (tx, rx) = mpsc::channel();
    let drain = std::thread::spawn(move || {
        for line in reader.lines() {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let result = read_report(&rx, Duration::from_secs(120));
    let timed_out = matches!(result, Ok((_, true)));
    if timed_out || result.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let _ = drain.join();
    let (report, _) = result?;
    if timed_out {
        eprintln!("Optional prompt lookup timed out. Using the completed placement trials.");
    } else {
        ensure!(
            status.success(),
            "Spud trial failed. {}",
            report["error"]
                .as_str()
                .unwrap_or("See the messages above.")
        );
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_stalled_optional_trial_can_use_the_checkpoint() -> Result<()> {
        let (tx, rx) = mpsc::channel();
        let saved = r#"@placement {"winner":0,"results":[{"score_s":0.0001}]}"#;
        tx.send(Ok(saved.into()))?;
        tx.send(Ok("@sample".into()))?;
        tx.send(Ok(r#"{"winner":1}"#.into()))?;
        let (full, timed_out) = read_report(&rx, Duration::ZERO)?;
        assert!(!timed_out && full["winner"] == 1);
        tx.send(Ok(saved.into()))?;
        let (prior, timed_out) = read_report(&rx, Duration::ZERO)?;
        assert!(timed_out && prior["winner"] == 0);
        tx.send(Ok(saved.into()))?;
        drop(tx);
        assert!(read_report(&rx, Duration::ZERO).is_err());
        Ok(())
    }
}
