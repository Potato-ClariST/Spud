"""Stage an isolated V5 compact IQ3 prefill experiment on top of iqfix."""
import argparse
import difflib
import json
from pathlib import Path

import iqfix


RUST = "src/resident/weights/quant/prefill_trial.rs"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("review direct prefill insertion point " + repr(old))
    return text.replace(old, new, 1)


def device_code(header, kernel):
    # Keep the tested ABI and exact kernel body. Instantiate only the full
    # scale cache and give module-local declarations their own namespace.
    if any(name in header for name in ("iq_direct_v5", "input_fast_", "SPUD_DIRECT_IQ")):
        raise ValueError("duplicate direct kernel declarations")
    for q in (10, 12):
        if kernel.count(f"INPUT_IQ(fast,{q},false)") != 1:
            raise ValueError("review input_fast exports")
        kernel = replace_once(kernel, f"INPUT_IQ(alt,{q},true)\n", "")
    if "INPUT_IQ(alt," in kernel or "input_alt_" in kernel:
        raise ValueError("unexpected alternate export")
    kernel = replace_once(kernel, "namespace iq_input {", "namespace iq_direct_v5 {")
    kernel = replace_once(kernel, "iq_input::run<", "iq_direct_v5::run<")
    kernel = kernel.replace("INPUT_IQ", "SPUD_DIRECT_IQ")
    marker = "#undef REORDER_IQ\n}"
    return replace_once(header, marker, marker + "\n\n" + kernel + "\n")


def rust_code(code):
    code = replace_once(code, "    layout: usize,", """    layout: usize,
    direct_max: usize,
    direct_s_max: usize,
    capture: bool,""")
    code = replace_once(code, "        Options {\n", """        let direct_max = int("SPUD_I8_DIRECT_MAX",0usize).min(8192);
        Options {
            direct_max,
            direct_s_max: int("SPUD_I8_DIRECT_S_MAX",direct_max).min(8192),
            capture: std::env::var_os("SPUD_I8_CAPTURE").is_some(),
""")
    # A missing limit preserves the old IQ3 ordering path. An explicit zero
    # for S, with the global experiment enabled, opts all S batches into FP16.
    marker = "/// Restrict this to the noninterleaved, per-layer prompt loop."
    code = replace_once(code, marker, """fn direct_limit(opt: &Options, enc: Encoding) -> Option<usize> {
    if opt.direct_max == 0 || opt.layout != 2 { return None; }
    match enc {
        IQ3_XXS => Some(opt.direct_max),
        IQ3_S => Some(opt.direct_s_max),
        _ => None,
    }
}

fn separate(dst: Span, live: &[Span]) -> bool {
    let a = u64::from(dst);
    live.iter().all(|&s| {
        let b = u64::from(s);
        if a <= b { b-a >= dst.size() as u64 } else { a-b >= s.size() as u64 }
    })
}

""" + marker)
    marker = "        && layout.gate == layout.up && match layout.gate {"
    code = replace_once(code, marker, """        && direct_limit(opt,layout.gate).is_none_or(|max| tokens <= max)
""" + marker)
    code = replace_once(code, "    kernel: &'static std::ffi::CStr,",
                        """    kernel: &'static std::ffi::CStr,
    direct_panel: Option<Span>,""")
    # The ordinary path must check weight aliasing before packing q. For
    # early overlap the existing early_layout checked the whole upload ring.
    marker = "    let (cache, ordered) = match state {"
    code = replace_once(code, marker, """    if direct_limit(options(),enc).is_some()
        && (gpu.capturing() || !separate(q,&[gate,up])) {
        return Ok(false);
    }
""" + marker)
    # The early phase still only sees the five activation/descriptor spans.
    # Publication of an Ordered value does not launch or access weight data.
    marker = "    let nt=tiles.size()/12;"
    code = replace_once(code, marker, """    let limit = direct_limit(opt,enc);
    if limit.is_some_and(|max| tokens > max) { return Ok(None); }
""" + marker)
    marker = "    static SEEN: AtomicU32 = AtomicU32::new(0);"
    code = replace_once(code, marker, """    // layout == 2 below already requires IQ3, schedule 2 and reuse.
    // The original candidate and every original valid condition passed.
    // Keep all possible down rows below the persistent compact input.
    let direct = layout == 2 && limit.is_some_and(|max| (128..=max).contains(&tokens))
        && !opt.capture && !gpu.capturing() && cache.is_some() && n > 0
        && q.size() >= tokens*8192 + tokens*2176 && n*1024 <= tokens*8192
        && tiles.size().is_multiple_of(12) && pairs.size().is_multiple_of(4)
        && u64::from(tiles).is_multiple_of(4) && u64::from(pairs).is_multiple_of(4)
        && separate(q,&[work,x,tiles,pairs]);
    // Explicit direct experiments must not silently include an ordered
    // IQ3 launch when capacity, layout, cache or safety checks fail.
    if limit.is_some() && !direct {
        if opt.trace {
            eprintln!("i8-prefill direct fallback {enc:?} tokens={tokens} pairs={n}");
        }
        return Ok(None);
    }
    let (flag,kernel) = match enc {
        IQ3_XXS if direct => (8,c"input_fast_10"),
        IQ3_S if direct => (16,c"input_fast_12"),
        _ => (flag,kernel),
    };
""" + marker)
    marker = '        eprintln!("i8-prefill hit {kernel:?} tokens={tokens} pairs={n} tiles={nt} bytes={ordered}");'
    code = replace_once(code, marker, """        let written = if direct { 0 } else { ordered };
""" + marker.replace("{ordered}", "{written}"))
    reorder = """    gpu.grid(reorder,reorder.to_str()?,[16,nt],128,
             &mut [panel.into(),work.into(),2048u32.into(),u32::try_from(tokens)?.into(),tiles.into(),pairs.into()])?;"""
    code = replace_once(code, reorder, """    if !direct {
        gpu.grid(reorder,reorder.to_str()?,[16,nt],128,
                 &mut [panel.into(),work.into(),2048u32.into(),u32::try_from(tokens)?.into(),tiles.into(),pairs.into()])?;
    }""")
    code = replace_once(code, "Ordered { enc, kernel, shape: (n,tokens),",
                        "Ordered { enc, kernel, direct_panel: direct.then_some(panel), shape: (n,tokens),")
    # Original early-layout, wait event, prepared-span validation, cache,
    # deferred half fallback and post-launch trace are all kept in place.
    old = """    gpu.grid(kernel,kernel.to_str()?,[8,tiles.size()/12],128,
             &mut [gate.into(),up.into(),work.into(),q.into(),2048u32.into(),512u32.into(),
                   u32::try_from(n)?.into(),tiles.into(),0u32.into()])?;"""
    code = replace_once(code, old, """    if let Some(panel) = prepared.direct_panel {
        // Only try_gate receives the weights, after the original upload wait.
        gpu.grid(kernel,kernel.to_str()?,[8,tiles.size()/12],128,
                 &mut [gate.into(),up.into(),panel.into(),q.into(),2048u32.into(),512u32.into(),
                       u32::try_from(n)?.into(),u32::try_from(tokens)?.into(),tiles.into(),pairs.into()])?;
    } else {
        gpu.grid(kernel,kernel.to_str()?,[8,tiles.size()/12],128,
                 &mut [gate.into(),up.into(),work.into(),q.into(),2048u32.into(),512u32.into(),
                       u32::try_from(n)?.into(),tiles.into(),0u32.into()])?;
    }""")
    return code


def stage(dst):
    iqfix.stage(dst)
    record = dst / "experiment.patch"
    manifest = dst / "experiment-sha.json"
    paths = set(json.loads(manifest.read_text(encoding="utf8")))
    delta = [record.read_text(encoding="utf8")]
    root = dst / "crates/spud"
    kernel = (iqfix.LAB / "input_fast.hpp").read_text(encoding="utf8")
    for name, edit in (("prefill_trial.hpp", lambda s: device_code(s, kernel)), (RUST, rust_code)):
        path = root / name
        before = path.read_text(encoding="utf8")
        after = edit(before)
        path.write_text(after, encoding="utf8")
        paths.add(path.relative_to(dst).as_posix())
        delta.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                          "iqfix/" + name, "direct/" + name))
    record.write_text("".join(delta), encoding="utf8")
    paths.add(record.relative_to(dst).as_posix())
    for source in ("input_fast.hpp", "direct_prefill.py"):
        path = dst / "tests/wmma" / source
        if path.is_file():
            paths.add(path.relative_to(dst).as_posix())
    manifest.write_text(json.dumps({key: iqfix.sha(dst / key) for key in sorted(paths)},
                                   indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dst", type=Path)
    stage(parser.parse_args().dst)
