"""Embed an already inspected code object with the fifth-round binaries unchanged."""
import argparse
import difflib
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stage_direct
from replay import sha, load, save

SLOTS = dict(q5_in="q5x", q5_in_full="q5x", q5_out="q5x", q5_out_full="q5x",
             mixed="gqax", sparse="gqax", scan="gdnx", conv="convx", norm="normx", hc="hcx",
             xxs="(?:balanced|weave)",iq3s="(?:balanced|weave)",hcdown="hcxd")


def stage(dst, module, selection, routed, hcdown):
    selected = load(selection)
    for key, name in selected.items():
        if key not in SLOTS or not re.fullmatch(SLOTS[key] + "_[a-z0-9_]+", name):
            raise ValueError(f"unknown symbol {key}={name}")
        if SLOTS[key] == "q5x" and (name.endswith("_full") and not key.endswith("_full")
                                    or name in {"q5x_half","q5x_quarter","q5x_slice"}):
            raise ValueError(f"unsafe tail {key}={name}")
        if name=="normx_fast":
            raise ValueError("failed injection guard")
    if not selected:
        raise ValueError("empty build")
    stage_direct.stage(dst)
    direct = Path("target/lab-direct/experiment-sha.json")
    if direct.exists() and load(direct) != load(dst/"experiment-sha.json"):
        raise ValueError("staged fifth-round inputs do not match")
    changes, manifest = [], {}
    base = dst / "crates/spud"
    gpu = "src/resident/gpu/"

    def edit(name, *edits, initial=None):
        file = base/name
        text = old = file.read_text(encoding="utf8") if initial is None else ""
        if initial is not None:
            if file.exists():
                raise FileExistsError(file)
            text = initial
        for old_part, new_part in edits:
            if text.count(old_part) != 1:
                raise ValueError(f"review {file}: {old_part}")
            text = text.replace(old_part, new_part)
        file.write_text(text, encoding="utf8", newline="\n")
        manifest[name] = sha(file)
        changes.extend(difflib.unified_diff(old.splitlines(True), text.splitlines(True), "direct/"+name,"pipeline/"+name))

    shutil.copyfile(module, base/"pipeline.hsaco")
    manifest["pipeline.hsaco"] = sha(module)
    shutil.copyfile(routed, base/"routed.hsaco")
    manifest["routed.hsaco"] = sha(routed)
    shutil.copyfile(hcdown, base/"hcdown.hsaco")
    manifest["hcdown.hsaco"] = sha(hcdown)
    from hcdown.bench_hcdown import PIPE
    w,t=PIPE[selected["hcdown"].removeprefix("hcxd_")]
    if not (selected.get("xxs","").endswith("_10") and selected.get("iq3s","").endswith("_12")):
        raise ValueError("both routed formats must match the selected module")
    # Module-local symbol names contain volatile suffixes even when .text,
    # .rodata and AMD metadata match. Pin the actual previous build for A/B.
    [objects] = Path("target/direct/release/build/spud").glob("*/out/kernels.hsaco")
    frozen = base / "pinned"
    frozen.mkdir()
    for unit in ("kernels", "gqa16", "mmq", "quants", "vision"):
        image = f"{unit}.hsaco"
        shutil.copyfile(objects.parent/image, frozen/image)
        manifest["pinned/"+image] = sha(frozen/image)
    whitelist = " | ".join(json.dumps(s) for s in sorted(set(selected.values())))
    edit("build.rs",
         ('    for module in ["kernels", "vision", "mmq", "gqa16", "quants"] {',
          '''    for unit in ["kernels", "vision", "mmq", "gqa16", "quants"] {
        println!("cargo::rerun-if-changed=pinned/{unit}.hsaco");
        std::fs::copy(format!("pinned/{unit}.hsaco"), dir.join(format!("{unit}.hsaco"))).unwrap();
    }
    println!("cargo::rerun-if-changed=pipeline.hsaco");
    std::fs::copy("pipeline.hsaco", dir.join("pipeline.hsaco")).unwrap();
    println!("cargo::rerun-if-changed=routed.hsaco");
    std::fs::copy("routed.hsaco", dir.join("routed.hsaco")).unwrap();
    println!("cargo::rerun-if-changed=hcdown.hsaco");
    std::fs::copy("hcdown.hsaco", dir.join("hcdown.hsaco")).unwrap();
    for module in ["kernels", "vision", "mmq", "gqa16", "quants", "pipeline", "routed","hcdown"] {'''),
         ('            let signature = &kernel.signature;',
          f'''            if matches!(module, "pipeline"|"routed"|"hcdown") && !matches!(name, {whitelist}) {{ continue; }}
            let signature = &kernel.signature;'''),
         ('                "quants" => "Quants",','                "quants" => "Quants",\n                "pipeline" => "Pipeline",\n                "routed" => "Routed",\n                "hcdown" => "HcDown",'),
         ('    src.push_str("_=>anyhow::bail!',
          f'''    for name in [{whitelist.replace(" | ",", ")}] {{
        assert!(symbols.contains(name), "missing selected kernel {{name}}");
    }}
    src.push_str("_=>anyhow::bail!'''))
    edit(gpu+"chosen.rs", initial=f"""const HD_ROWS:usize={w};
const HD_COLS:usize={t};
pub(super) const HD_THREADS:usize={2*t};
""" + '''fn chosen(slot: &str) -> Option<&'static CStr> {
    Some(match slot {
''' + ''.join(f'        "{key}" => c"{value}",\n' for key,value in sorted(selected.items())) +
         '        _ => return None,\n    })\n}\n')
    edit(gpu+"pipeline.rs", initial=Path(__file__).with_name("pipeline.rs").read_text(encoding="utf8"))
    edit(gpu+"mod.rs", ("mod launch;", "mod launch;\nmod pipeline;"),
         ("    module: Device,", "    pipeline: pipeline::Experiment,\n    module: Device,"),
         ("        let kernels = load_kernels(&module, dense)?;",
          "        let pipeline = pipeline::Experiment::load(dense)?;\n        let kernels = load_kernels(&module, dense, &pipeline)?;"),
         ("            module,", "            pipeline,\n            module,"))
    edit(gpu+"launch.rs", ("    Quants,\n}", "    Quants,\n    Pipeline,\n    Routed,\n    HcDown,\n}"),
         ("fn load_kernels(device: &Device, dense: bool)", "fn load_kernels(device: &Device, dense: bool, pipeline: &pipeline::Experiment)"),
         ("            Unit::Core => device.module(),",
          """            Unit::Pipeline if pipeline.handle.is_null() => continue,
            Unit::Pipeline => pipeline.handle,
            Unit::Routed if pipeline.routed.is_null() => continue,
            Unit::Routed => pipeline.routed,
            Unit::HcDown if pipeline.down.is_null() => continue,
            Unit::HcDown => pipeline.down,
            Unit::Core => device.module(),"""),
         ("        let [blocks, rows] = grid_dimensions([blocks, rows])?;",
          '''        let (name, [blocks,rows], marker) = if self.pipeline.enabled() && stream.is_null()
            && self.capture.get().is_null() && self.window.is_none() && self.policy.prompt16 {
            self.pipeline.select(name, [blocks,rows], threads, args)?
        } else {
            (name,[blocks,rows],0)
        };
        let threads=if marker == 4096 {pipeline::HD_THREADS} else {threads};
        let [blocks, rows] = grid_dimensions([blocks, rows])?;'''),
         ("""            if let Some((func, addr)) = stamp {
                verify_costs::stamp(func, addr, stream)?;
            }""",
          '''            if let Some((func, addr)) = stamp {
                verify_costs::stamp(func, addr, stream)?;
            }
            if marker != 0 {
                self.pipeline.record(name, [blocks,rows], marker, args);
            }'''))
    (dst/"pipeline.patch").write_text("".join(changes),encoding="utf8")
    save(dst/"pipeline-sha.json",manifest)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dst",type=Path)
    p.add_argument("module",type=Path)
    p.add_argument("selection",type=Path)
    p.add_argument("routed",type=Path)
    p.add_argument("hcdown",type=Path)
    a=p.parse_args()
    stage(a.dst,a.module,a.selection,a.routed,a.hcdown)
