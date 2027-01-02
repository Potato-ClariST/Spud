use super::*;
use std::io::Read;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::{
    ffi::OsString,
    os::windows::ffi::OsStringExt,
    ptr::{null, null_mut},
    thread,
};
use windows_sys::Win32::UI::{
    Controls::Dialogs::*, Shell::ShellExecuteW, WindowsAndMessaging::SW_SHOWNORMAL,
};

#[derive(clap::Args)]
pub struct Options {
    /// Supported .gguf (first shard) or .spud v2 pack. Omit to reopen the last model.
    model: Option<PathBuf>,
    /// Qwen4 GGUF only. Defaults to the matching .spudple beside the GGUF.
    #[arg(long)]
    ple: Option<PathBuf>,
    /// Optional text-only DFlash-2 draft GGUF (Muse, Nano SWIM-S preview or Qwen4).
    #[cfg_attr(feature = "dflash-eval", arg(long, conflicts_with_all = ["mtp_ngram", "no_mtp_ngram"]))]
    #[cfg_attr(not(feature = "dflash-eval"), arg(skip))]
    dflash2: Option<PathBuf>,
    #[arg(long,alias="context",value_parser=context)]
    ctx: Option<u64>,
    #[arg(long,default_value="14938",value_parser=clap::value_parser!(u16).range(1..))]
    port: u16,
    /// Run the full placement, CPU thread and SSD queue sweep.
    #[arg(long)]
    retune: bool,
    /// Require prompt lookup, alongside MTP-2 on Qwen4.
    #[arg(long, conflicts_with = "no_mtp_ngram")]
    mtp_ngram: bool,
    /// Disable prompt lookup, retaining MTP-2 on Qwen4.
    #[arg(long)]
    no_mtp_ngram: bool,
    /// Try extra temporary experts from spare VRAM during chat, after setup.
    #[arg(long, conflicts_with = "setup_only")]
    dynamic_experts: bool,
    /// Use FP16 WMMA sparse page scores for long prompts (default).
    #[arg(long, conflicts_with_all = ["setup_only", "exact_scores"])]
    wmma_scores: bool,
    /// Use FP32 sparse page scores for this session.
    #[arg(long)]
    exact_scores: bool,
    /// Use the earlier Q8 kernels for long prompts in this session.
    #[arg(long)]
    q8_prompt: bool,
    #[arg(long)]
    no_browser: bool,
    #[arg(long)]
    setup_only: bool,
}
fn context(s: &str) -> Result<u64, &'static str> {
    match s.to_ascii_uppercase().as_str() {
        "64K" | "65536" => Ok(65536),
        "128K" | "131072" => Ok(131072),
        "256K" | "262144" => Ok(262144),
        "512K" | "524288" => Ok(524288),
        "1M" | "1048576" => Ok(1048576),
        _ => Err("choose 64K, 128K, 256K, 512K or 1M"),
    }
}
mod gguf;
mod picker;
mod server;
pub(super) use picker::picker;
fn existing(port: u16) -> Result<bool> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    match std::net::TcpListener::bind(addr) {
        Ok(_) => return Ok(false),
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {}
        Err(e) => return Err(e.into()),
    }
    let mut response = stream::agent(3)
        .get(format!("http://{addr}/health"))
        .call()
        .with_context(|| format!("port {port} is occupied"))?;
    let mut bytes = vec![];
    response
        .body_mut()
        .as_reader()
        .take(16384)
        .read_to_end(&mut bytes)?;
    let health: serde_json::Value =
        serde_json::from_slice(&bytes).with_context(|| format!("port {port} is occupied"))?;
    ensure!(
        response.status() == 200
            && health["status"] == "ok"
            && health["busy"].is_boolean()
            && health["queued"].is_u64()
            && health["queue_size"].is_u64(),
        "port {port} is occupied"
    );
    Ok(true)
}
// Closing the launcher (including console termination) closes the last
// non-inheritable job handle. Only our own worker and its descendants are members.
pub(super) fn bind_worker(child: &std::process::Child) -> Result<OwnedHandle> {
    use windows_sys::Win32::System::JobObjects::*;
    // SAFETY: CreateJobObjectW returns a fresh handle or NULL. The job and
    // child handles and the initialized limits live through both calls.
    unsafe {
        let handle = CreateJobObjectW(null(), null());
        if handle.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        let job = OwnedHandle::from_raw_handle(handle);
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            handle,
            JobObjectExtendedLimitInformation,
            std::ptr::from_ref(&limits).cast(),
            std::mem::size_of_val(&limits) as u32,
        ) == 0
            || AssignProcessToJobObject(handle, child.as_raw_handle()) == 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(job)
    }
}
fn open(o: &Options) {
    let url = format!("http://127.0.0.1:{}/", o.port);
    eprintln!("Spud chat is ready at {url}");
    if !o.no_browser {
        let url = url.encode_utf16().chain([0]).collect::<Vec<_>>();
        // Only the numeric loopback port is variable. No shell command is constructed.
        if unsafe {
            ShellExecuteW(
                null_mut(),
                null(),
                url.as_ptr(),
                null(),
                null(),
                SW_SHOWNORMAL,
            )
        } as usize
            <= 32
        {
            eprintln!("Open the URL above in your browser.");
        }
    }
}

// Aim near 70% of usable VRAM including the fixed buffers. A two
// percentage point step scales with the device and the pack's average
// expert size. The planner checks exact layer sizes again for each trial.
fn counts(
    optimize::ExpertRange { low, high, count }: optimize::ExpertRange,
    total: u64,
    fixed: u64,
    expert: u64,
    full: bool,
) -> Vec<u64> {
    let step = (total / 50 / expert).clamp(1, ((high - low) / 3).max(1));
    let ceiling = if high == count {
        high
    } else {
        high - step.min((high - low).saturating_sub(2))
    };
    let target = (total / 10 * 7).saturating_sub(fixed) / expert;
    let first = (low + step).min(ceiling);
    let base = target.clamp(first, ceiling.saturating_sub(step).max(first));
    let mut out = vec![base];
    let mut add = |n: u64| {
        let n = n.clamp(low, ceiling);
        if !out.contains(&n) {
            out.push(n);
        }
    };
    add(base.saturating_sub(step));
    add(if high == count { high } else { base + step });
    if full {
        add(base.saturating_sub(step * 2));
        add(base + step * 2);
        add(ceiling);
    }
    out
}

fn browser_settings(o: &optimize::Options) -> Value {
    let mut s = o.defaults();
    if s["ple_queue_depth"].is_null() {
        s["ple_queue_depth"] = crate::plan::DEFAULT_PLE_DEPTH.into();
    }
    s
}

fn skip_fallback(full: bool, results: &[Value]) -> bool {
    !full && !results.is_empty()
}

fn rank_placements(results: &mut [Value]) {
    let score = |v: &Value| v["score_s"].as_f64().unwrap();
    // A single short sample can be noisy. Prefer the first passing
    // placement when its score is within 2% of the fastest one.
    if let Some(best) = results.iter().map(score).min_by(f64::total_cmp) {
        let first = usize::from(score(&results[0]) <= best * 1.02);
        results[first..].sort_by(|a, b| score(a).total_cmp(&score(b)));
    }
}

fn configure(o: &optimize::Options, dir: &Path, retune: bool) -> Result<(Value, Value)> {
    let files = identity(&o.model, None, None)?;
    let mut key = None;
    let mut choices = vec![];
    let pins = o.explicit();
    let tiles = pins["prefill_chunk"]
        .as_u64()
        .map_or_else(|| vec![4096, 2048], |v| vec![v]);
    for tile in tiles {
        let mut s = browser_settings(o);
        s["prefill_chunk"] = tile.into();
        match o.plan(&s, key.as_deref()) {
            Err(e) => eprintln!("Skipping {tile} rows. {e:#}"),
            Ok(plan) => {
                if pins["ple_queue_depth"].is_null() {
                    s["ple_queue_depth"] = crate::plan::automatic::storage_depths(
                        plan["hardware"]["storage"].get("ple"),
                    )[0]
                    .into();
                }
                let range = optimize::bounds(&plan)?;
                key = Some(plan["profile_key"].as_str().unwrap().to_owned());
                let p = &plan["placement"];
                let fixed = number(p, "gpu_required")?
                    .checked_sub(number(p, "gpu_expert_bytes")?)
                    .context("invalid fixed GPU size")?;
                let available = number(&plan["budget"], "gpu_available")?;
                eprintln!("Usable VRAM {} MiB for {tile} rows", available / MIB);
                let expert = number(&plan["weights"], "experts")? / range.count;
                let candidates = pins["gpu_experts"].as_u64().map_or_else(
                    || counts(range, available, fixed, expert, retune),
                    |n| vec![n],
                );
                for n in candidates
                    .into_iter()
                    .take(if retune { usize::MAX } else { 1 })
                {
                    s["gpu_experts"] = n.into();
                    choices.push(s.clone());
                }
            }
        }
    }
    let key = key.context("no safe placement fits. Free memory or choose a smaller context")?;
    let path = dir.join(format!("{key}.json"));
    let recheck = |s: &Value| {
        ensure!(
            files == identity(&o.model, None, None)?,
            "model, sidecar or executable changed"
        );
        o.plan(s, Some(&key))
    };
    if !retune
        && let Ok(saved) = read(&path)
        && saved["key"] == key
        && saved["files"] == files
        && saved["workload"] == WORKLOAD
        && saved["speculation"] == o.mode()
        && (matches!(saved["tile"].as_u64(), Some(2048 | 4096))
            || (pins["prefill_chunk"].is_u64() && saved["tile"] == pins["prefill_chunk"]))
        && saved["experts"].is_u64() // Rechecked against the live plan below.
        && saved["threads"]
            .as_u64()
            .is_some_and(|n| (1..=1024).contains(&n))
        && saved["ple_queue_depth"]
            .as_u64()
            .is_some_and(|n| (1..=64).contains(&n))
    {
        let mut s = o.defaults();
        for (field, k) in [
            ("prefill_chunk", "tile"),
            ("gpu_experts", "experts"),
            ("threads", "threads"),
            ("ple_queue_depth", "ple_queue_depth"),
        ] {
            s[field] = saved[k].clone()
        }
        if pins.as_object().unwrap().iter().all(|(k, v)| s[k] == *v) && recheck(&s).is_ok() {
            eprintln!("Reusing measured browser profile.");
            return Ok((s, files));
        }
    }
    eprintln!("Checking model and sidecar integrity ...");
    calibration::validate_context(
        &crate::Model::open(&o.model, true)?,
        number(&o.defaults(), "ctx")?,
    )?;
    let mut results = vec![];
    for s in &choices {
        if skip_fallback(retune, &results) {
            break;
        }
        eprintln!(
            "Measuring {} rows with {} GPU experts ...",
            s["prefill_chunk"], s["gpu_experts"]
        );
        let trial = recheck(s).and_then(|plan| {
            calibration::measure(
                &mut o.command("serve", s)?,
                s,
                &plan,
                o.mode(),
                crate::plan::MIN_GPU_MARGIN_MIB,
                if retune {
                    calibration::Trial::Browser
                } else {
                    calibration::Trial::Startup
                },
            )
        });
        match trial {
            Ok(mut v) => {
                // Keep the measured drive depth and every other trial setting
                // together through ranking and fallback.
                v["settings"] = s.clone();
                if retune {
                    eprintln!(
                        "  {} prefill, {} decode tokens/s",
                        v["prefill_tps"], v["decode_tps"]
                    );
                } else {
                    eprintln!(
                        "  Warm-up passed with {} MiB DXGI margin",
                        v["min_dxgi_margin_mib"]
                    );
                }
                results.push(v)
            }
            Err(e) => eprintln!("  Skipping trial. {e:#}"),
        }
    }
    if retune {
        rank_placements(&mut results);
    }
    for trial in &results {
        let s = trial["settings"].clone();
        if recheck(&s).is_err() {
            continue;
        }
        let (chosen, hardware) = if retune {
            match o.refine(&s, &key) {
                Ok(refined) => refined,
                Err(e) => {
                    eprintln!("  Skipping placement. {e:#}");
                    continue;
                }
            }
        } else {
            (s, Value::Null)
        };
        recheck(&chosen)?;
        save(
            &path,
            &json!({"key":key,"files":files,"workload":WORKLOAD,"speculation":o.mode(),
            "full_tune":retune,"tile":trial["tile"],"experts":trial["experts"],"threads":chosen["threads"],"ple_queue_depth":chosen["ple_queue_depth"],
            "trials":results,"hardware":hardware}),
        )?;
        return Ok((chosen, files));
    }
    bail!("no placement passed the response and memory checks")
}

pub fn run(args: Options) -> Result<()> {
    if existing(args.port)? {
        ensure!(
            !(args.retune
                || args.model.is_some()
                || args.ple.is_some()
                || args.dflash2.is_some()
                || args.setup_only
                || args.ctx.is_some()
                || args.mtp_ngram
                || args.no_mtp_ngram
                || args.wmma_scores
                || args.exact_scores
                || args.q8_prompt
                || args.dynamic_experts),
            "stop the existing server before changing setup"
        );
        open(&args);
        return Ok(());
    }
    let dir = directory("browser")?;
    let guard = lock(&dir, "setup.lock")?;
    let last = dir.join("last.json");
    let saved = read(&last).unwrap_or_default();
    let selected = args.model.clone().or_else(|| {
        saved["model"]
            .as_str()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
    });
    let Some(model) = (if selected.is_some() {
        selected
    } else {
        picker()?
    }) else {
        return Ok(());
    };
    let model = std::path::absolute(model)?;
    let mut args = args;
    // Only reopen the saved draft with the exact saved target. An explicit
    // model, even the same file, starts with the normal default mode.
    #[cfg(feature = "dflash-eval")]
    if args.model.is_none()
        && args.dflash2.is_none()
        && !args.mtp_ngram
        && !args.no_mtp_ngram
        && saved["model"] == json!(model)
    {
        args.dflash2 = saved["dflash2"].as_str().map(PathBuf::from);
    }
    if let Some(draft) = &mut args.dflash2 {
        ensure!(
            draft.is_file()
                && draft
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf")),
            "Choose an existing DFlash-2 draft GGUF or specify a model without --dflash2."
        );
        *draft = std::path::absolute(&*draft)?;
        ensure!(*draft != model, "Choose a separate draft model");
    }
    if picker::direct(&model, args.ple.as_deref())? || args.dflash2.is_some() {
        return gguf::run(&args, model, &saved, &last, guard);
    }
    let ctx = args
        .ctx
        .or_else(|| {
            saved["ctx"].as_u64().filter(|n| {
                saved["model"] == json!(model)
                    && matches!(n, 65536 | 131072 | 262144 | 524288 | 1048576)
            })
        })
        .unwrap_or(262144);
    let mut o = optimize::Options::browser(model, ctx, args.mtp_ngram);
    o.exact_scores = args.exact_scores;
    o.q8_prompt = args.q8_prompt;
    o.browser_locks()?;
    let (config, files) = configure(&o, &dir, args.retune)?;
    save(&last, &json!({"model":o.model,"ctx":ctx}))?;
    eprintln!("Browser profile {config}, {}", o.mode());
    if args.setup_only {
        return Ok(());
    }
    ensure!(
        !existing(args.port)? && identity(&o.model, None, None)? == files,
        "port occupied or model changed during setup"
    );
    // Keep the setup trials fixed. Only the final, unlocked worker may
    // lower the measured count if memory pressure changed since setup.
    let mut launch = config.clone();
    let mut auto_prefill = false;
    if o.explicit()["gpu_experts"].is_null() {
        let count = launch
            .as_object_mut()
            .unwrap()
            .remove("gpu_experts")
            .context("missing browser expert count")?;
        launch["auto_gpu_experts"] = count;
        // Setup prompts are too short to measure wider tiles. The worker keeps
        // 8K rows only if they cost no permanent expert and reads stay fast.
        if o.explicit()["prefill_chunk"].is_null()
            && launch["prefill_chunk"] == crate::plan::BASE_TILE
        {
            launch.as_object_mut().unwrap().remove("prefill_chunk");
            auto_prefill = true;
        }
    }
    let mut command = o.command("serve", &launch)?;
    if auto_prefill {
        command.arg("--auto-prefill");
    }
    if args.dynamic_experts {
        command.arg("--dynamic-experts");
    }
    if args.wmma_scores {
        command.arg("--wmma-scores");
    }
    server::launch(&args, command, guard, None)
}

#[cfg(test)]
mod tests;
