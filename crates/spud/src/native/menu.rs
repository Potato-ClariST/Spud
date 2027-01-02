//! Interactive launcher. Run a regular subcommand in a fresh process so the
//! selected GPU is local to this launch and all existing CLI checks still apply.
use super::*;
use std::io::{self, BufRead, Write};

const CONTEXTS: &[(&str, &str)] = &[
    ("64K", "65536"),
    ("128K", "131072"),
    ("256K", "262144"),
    ("512K", "524288"),
    ("1M", "1048576"),
];

fn number(input: &mut impl BufRead, prompt: &str, max: usize, default: usize) -> Result<usize> {
    loop {
        print!("{prompt} [Enter = {default}, 0 = exit] > ");
        io::stdout().flush()?;
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 {
            return Ok(0);
        }
        let line = line.trim();
        if line.is_empty() {
            return Ok(default);
        }
        if let Ok(n) = line.parse::<usize>()
            && n <= max
        {
            return Ok(n);
        }
        println!("Enter a number from 0 to {max}.");
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Kind {
    Model,
    Projector,
    Mtp,
    Dflash,
}

fn candidate(path: &Path, kind: Kind) -> bool {
    let stem = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    let ext = path.extension().unwrap_or_default();
    if ext.eq_ignore_ascii_case("spud") {
        return kind == Kind::Model;
    }
    if !ext.eq_ignore_ascii_case("gguf") {
        return false;
    }
    if let Some((prefix, total)) = stem.rsplit_once("-of-")
        && total.parse::<u32>().is_ok()
        && let Some((_, index)) = prefix.rsplit_once('-')
        && let Ok(shard) = index.parse::<u32>()
        && shard != 1
    {
        return false;
    }
    if stem.contains("mmproj") {
        return kind == Kind::Projector;
    }
    if stem.contains("dflash") || stem.contains("draft") || stem.contains("swim-s") {
        return kind == Kind::Dflash;
    }
    if stem.contains("mtp") {
        return kind == Kind::Mtp;
    }
    kind == Kind::Model && !stem.contains("engram")
}

fn files(kind: Kind, model: Option<&Path>) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    let mut roots = vec![env::current_dir()?];
    if let Some(dir) = engine()?.parent() {
        roots.push(dir.to_owned());
    }
    let mut dirs = Vec::new();
    for dir in roots {
        dirs.extend([dir.join("model"), dir.join("models"), dir]);
    }
    if let Some(dir) = model.and_then(Path::parent) {
        dirs.push(dir.to_owned());
    }
    if kind == Kind::Dflash {
        let subdirs: Vec<_> = dirs
            .iter()
            .flat_map(|d| [d.join("DFlash2"), d.join("drafts")])
            .collect();
        dirs.extend(subdirs);
    }
    dirs.sort();
    dirs.dedup();
    for dir in dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };
        for item in entries.flatten() {
            let path = item.path();
            if candidate(&path, kind) && path.is_file() {
                paths.push(path);
            }
        }
    }
    paths.sort();
    paths.dedup();
    Ok(paths)
}

fn pick(input: &mut impl BufRead, kind: Kind, model: Option<&Path>) -> Result<Option<PathBuf>> {
    let mut paths = files(kind, model)?;
    let label = match kind {
        Kind::Model => "Model",
        Kind::Projector => "Vision projector (.gguf)",
        Kind::Mtp => "Nano MTP (.gguf)",
        Kind::Dflash => "DFlash-2 draft model (.gguf)",
    };
    println!("\n{label}");
    if kind == Kind::Model
        && let Ok(last) = read(&directory("browser")?.join("last.json"))
        && let Some(path) = last["model"]
            .as_str()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
    {
        paths.retain(|p| *p != path);
        paths.insert(0, path);
    }
    for (i, path) in paths.iter().enumerate() {
        println!("  {}  {}", i + 1, path.display());
    }
    let browse = paths.len() + 1;
    println!("  {browse}  Browse...");
    match number(input, label, browse, 1)? {
        0 => Ok(None),
        n if n == browse => chat::picker(),
        n => Ok(Some(paths.swap_remove(n - 1))),
    }
}

fn launch(api: bool, gpu: Option<i32>, model: &Path, ctx: &str, port: u16) -> Result<Command> {
    let mut cmd = Command::new(engine()?);
    if let Some(index) = gpu {
        cmd.env("SPUD_HIP_DEVICE", index.to_string());
    }
    if api {
        cmd.args(["serve", "--host", "127.0.0.1", "--model"]);
    } else {
        cmd.arg("chat");
    }
    cmd.arg(model)
        .args(["--ctx", ctx, "--port", &port.to_string()]);
    Ok(cmd)
}

pub fn run() -> Result<()> {
    let mut input = io::stdin().lock();
    println!("\nSpud\n  1  Browser chat\n  2  Local API server\n  3  Reopen last chat setup");
    let api = match number(&mut input, "Start", 3, 1)? {
        0 => return Ok(()),
        3 => {
            drop(input);
            ensure!(
                Command::new(engine()?).arg("chat").status()?.success(),
                "chat failed"
            );
            return Ok(());
        }
        mode => mode == 2,
    };

    let devices = crate::hip::devices()?;
    ensure!(
        !devices.is_empty(),
        "No compatible gfx1201 HIP device found."
    );
    let current = env::var("SPUD_HIP_DEVICE")
        .map(|s| format!("Use SPUD_HIP_DEVICE={s}"))
        .unwrap_or_else(|_| "Auto".into());
    println!("\nGPU\n  1  {current}");
    for (i, (_, name)) in devices.iter().enumerate() {
        println!("  {}  {name}", i + 2);
    }
    let gpu = match number(&mut input, "GPU", devices.len() + 1, 1)? {
        0 => return Ok(()),
        1 => None,
        n => Some(devices[n - 2].0),
    };
    let Some(model) = pick(&mut input, Kind::Model, None)? else {
        return Ok(());
    };
    println!("\nContext length");
    for (i, (label, _)) in CONTEXTS.iter().enumerate() {
        println!("  {}  {label}", i + 1);
    }
    let c = number(&mut input, "Context", CONTEXTS.len(), 3)?;
    if c == 0 {
        return Ok(());
    }
    let (label, ctx) = CONTEXTS[c - 1];
    let port = number(
        &mut input,
        "Local port",
        65535,
        if api { 8081 } else { 14938 },
    )? as u16;
    if port == 0 {
        return Ok(());
    }
    let mut cmd = launch(api, gpu, &model, ctx, port)?;
    let draft = if cfg!(feature = "dflash-eval") {
        println!(
            "\nDraft model\n  1  Default (no external draft)\n  2  DFlash-2 GGUF (text only, Nano SWIM-S preview)"
        );
        match number(&mut input, "Draft mode", 2, 1)? {
            0 => return Ok(()),
            2 => {
                let Some(path) = pick(&mut input, Kind::Dflash, Some(&model))? else {
                    return Ok(());
                };
                ensure!(
                    path != model
                        && path
                            .extension()
                            .is_some_and(|e| e.eq_ignore_ascii_case("gguf")),
                    "Choose a separate DFlash-2 GGUF file"
                );
                cmd.arg("--dflash2").arg(&path);
                println!("DFlash-2 draft: {}", path.display());
                true
            }
            _ => false,
        }
    } else {
        false
    };
    if api
        && !draft
        && model
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        println!(
            "\nOptional GGUF companions\n  1  None\n  2  Vision projector (Muse or Nano)\n  3  MTP (Nano)\n  4  Both (Nano)"
        );
        let extra = number(&mut input, "Companions", 4, 1)?;
        if extra == 0 {
            return Ok(());
        }
        for (enabled, kind, flag) in [
            (matches!(extra, 2 | 4), Kind::Projector, "--mmproj"),
            (matches!(extra, 3 | 4), Kind::Mtp, "--mtp"),
        ] {
            if enabled {
                let Some(path) = pick(&mut input, kind, Some(&model))? else {
                    return Ok(());
                };
                cmd.arg(flag).arg(path);
            }
        }
    }
    println!(
        "\n{}  /  {label}  /  http://127.0.0.1:{port}",
        model.display()
    );
    println!("  1  Start    0  Exit");
    if number(&mut input, "Confirm", 1, 1)? == 0 {
        return Ok(());
    }
    drop(input);
    ensure!(cmd.status()?.success(), "Spud startup or session failed");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn retry_default_exit_and_eof() -> Result<()> {
        let mut input = &b"x\n65536\n12\n\n0\n"[..];
        assert_eq!(number(&mut input, "", 12, 1)?, 12);
        assert_eq!(number(&mut input, "", 12, 2)?, 2);
        assert_eq!(number(&mut input, "", 12, 1)?, 0);
        assert_eq!(number(&mut input, "", 12, 1)?, 0);
        Ok(())
    }

    #[test]
    fn separate_models_from_companions_and_later_shards() {
        for name in ["DFlash2-Muse.gguf", "Nano-SWIM-S.gguf", "draft.gguf"] {
            assert!(candidate(Path::new(name), Kind::Dflash));
            assert!(!candidate(Path::new(name), Kind::Model));
        }
        for name in ["My Model.spud", "Qwen4-00001-of-00002.GGUF", "Muse.gguf"] {
            assert!(candidate(Path::new(name), Kind::Model));
        }
        for name in [
            "mmproj-Q8.gguf",
            "Nano-MTP.gguf",
            "model-00002-of-00002.gguf",
            "model.spudple",
            "draft.gguf",
        ] {
            assert!(!candidate(Path::new(name), Kind::Model));
        }
    }

    #[test]
    fn launch_arguments_round_trip() -> Result<()> {
        for api in [false, true] {
            for (_, ctx) in CONTEXTS {
                let path = Path::new(r"C:\My models\A & B.gguf");
                let cmd = launch(api, Some(4), path, ctx, 23456)?;
                let argv = cmd.get_args().collect::<Vec<_>>();
                assert!(argv.contains(&path.as_os_str()));
                assert!(!argv.contains(&"--mtp".as_ref()));
                assert!(
                    cmd.get_envs()
                        .any(|(k, v)| k == "SPUD_HIP_DEVICE" && v == Some("4".as_ref()))
                );
                let parsed =
                    crate::Cli::try_parse_from(std::iter::once(cmd.get_program()).chain(argv))?;
                assert_eq!(matches!(parsed.command, crate::Command::Chat(_)), !api);
            }
        }
        Ok(())
    }
}
