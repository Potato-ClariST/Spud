use super::*;

pub(super) fn companion(args: &Options, model: &Path, saved: &Value) -> Result<Option<PathBuf>> {
    let previous = || {
        saved["ple"]
            .as_str()
            .filter(|_| args.model.is_none() && saved["model"] == json!(model))
            .map(Path::new)
    };
    let Some(path) = args.ple.as_deref().or_else(previous) else {
        // Prefer the usual same-stem table, then the exact catalogue filenames.
        if !model.with_extension("spudple").is_file() {
            for quant in ["UD-IQ4_XS", "UD-Q4_K_XL"] {
                let filename = format!("Qwen4-35B-A3B-{quant}-00001-of-00002.gguf");
                if model.file_name() == Some(filename.as_ref()) {
                    let table = model.with_file_name(format!("{quant}-Q8.spudple"));
                    if table.is_file() {
                        return Ok(Some(std::path::absolute(table)?));
                    }
                }
            }
        }
        return Ok(None);
    };
    ensure!(
        path.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("spudple"))
            && path.is_file(),
        "Choose a matching .spudple with --ple or use Build PLE in Spud Console."
    );
    Ok(Some(std::path::absolute(path)?))
}

pub(super) fn command(
    action: &str,
    args: &Options,
    model: &Path,
    ple: Option<&Path>,
    ctx: Option<u64>,
) -> Result<Command> {
    let mut cmd = cli(action)?;
    cmd.arg("--model").arg(model);
    if let Some(path) = ple {
        cmd.arg("--ple").arg(path);
    }
    if let Some(ctx) = ctx {
        cmd.arg("--ctx").arg(ctx.to_string());
    }
    if let Some(draft) = &args.dflash2 {
        cmd.arg("--dflash2").arg(draft);
    }
    cmd.args(args.exact_scores.then_some("--exact-scores"));
    cmd.args(args.q8_prompt.then_some("--q8-prompt"));
    cmd.args(args.mtp_ngram.then_some("--ngram"));
    // Qwen4 already defaults to MTP without lookup. Muse and Nano can
    // automatically tune lookup, so pin it off when explicitly requested.
    if args.no_mtp_ngram && !crate::Model::describe(model, ple)?.spec.is_qwen4() {
        cmd.arg("--no-mtp");
    }
    if action == "serve" {
        cmd.arg("--tune-on-start");
        cmd.args(args.dynamic_experts.then_some("--dynamic-experts"));
        cmd.args(args.wmma_scores.then_some("--wmma-scores"));
    } else {
        cmd.arg("--suite");
    }
    Ok(cmd)
}

pub(super) fn run(
    args: &Options,
    model: PathBuf,
    saved: &Value,
    last: &Path,
    guard: File,
) -> Result<()> {
    let ple = companion(args, &model, saved)?;
    let ctx = args.ctx.or_else(|| {
        saved["ctx"].as_u64().filter(|n| {
            args.model.is_none()
                && saved["model"] == json!(model)
                && matches!(n, 65536 | 131072 | 262144 | 524288 | 1048576)
        })
    });
    let config = json!({"model":model,"ple":ple,"ctx":ctx,"dflash2":args.dflash2});
    let prepare = |action| command(action, args, &model, ple.as_deref(), ctx);
    if args.setup_only || args.retune {
        let (mut child, _job) = server::spawn(prepare("optimize")?)?;
        ensure!(child.wait()?.success(), "GGUF setup failed");
        if args.setup_only {
            return save(last, &config);
        }
        ensure!(!existing(args.port)?, "port occupied during setup");
    }
    server::launch(args, prepare("serve")?, guard, Some((last, &config)))
}
