"""Stage a disposable prefill build. No writes to the source engine or user profiles."""
import argparse
import difflib
import json
from pathlib import Path
import shutil
import subprocess

from replay import sha

LAB=Path("tests/wmma")


def section(path, start, end):
    text=(LAB/path).read_text(encoding="utf8")
    if text.count(start)!=1 or text.count(end)!=1 or text.index(end)<=text.index(start):
        raise ValueError(f"review source boundaries: {path}")
    return text[text.index(start):text.index(end)]


def device_code():
    # Select declarations and kernels from the tested standalone files, not other test exports.
    return "\n".join([
        "#pragma once",
        section("code_products.hpp","namespace codes {","__device__ __forceinline__ Pair e4"),
        section("code_products.hpp","__device__ __forceinline__ Acc dot","enum Mode {")+"\n}",
        section("reuse.hip","namespace reuse {","struct Input {")+"\n}",
        section("tiles.hip","namespace tiles {","// Make a K-major"),
        section("tiles.hip","// Keep the two independent","// 2 or 4 K-groups")+"\n}",
        section("tiles.hip","// 16 input rows x K256","#define TILE("),
        section("schedule.hip","namespace schedule {","#define BINS("),
        "EXPERT(10,ahead,0,true,true,Native)",
        "EXPERT(12,ahead,0,true,true,Native)",
        "EXPERT(7,header,0,true,false,Native)",
        "EXPERT(7,ahead,0,true,true,Native)",
        "#undef EXPERT\n",
    ])


def stage(dst):
    if dst.exists() or not dst.resolve().is_relative_to(Path("target").resolve()):
        raise ValueError("new directory under target required")
    entries=subprocess.check_output(
        ["git","ls-files","-z","--cached","--others","--exclude-standard","--",
         "Cargo.lock","Cargo.toml","tools","third_party","crates","build","tests","README.md","LICENSE"]
    ).decode("utf8").split("\0")
    dst.mkdir()
    for file in filter(None,entries):
        src=Path(file)
        if src.is_symlink() or not src.is_file():
            raise ValueError(file)
        (dst/src).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dst/src)
    root=dst/"crates/spud"
    resident=root/"src/resident"
    trial=resident/"weights/quant/prefill_trial.rs"
    shutil.copyfile(LAB/"prefill_trial.rs",trial)
    header=root/"prefill_trial.hpp"
    header.write_text(device_code(),encoding="utf8")
    changes=[]
    hashes={}
    def patch(name,*edits):
        file=root/name
        before=value=file.read_text(encoding="utf8")
        for old,new in edits:
            if value.count(old)!=1:
                raise ValueError("review stale insertion point "+str(file))
            value=value.replace(old,new)
        file.write_text(value,encoding="utf8")
        changes.extend(difflib.unified_diff(before.splitlines(True),value.splitlines(True),
                                            "original/"+name,"trial/"+name))
        hashes[name]=sha(file)

    inc='#include "prompt16_formats.hip"'
    patch("quants.hip",(inc,inc+'\n#ifdef SPUD_WMMA_TRIAL\n#include "prefill_trial.hpp"\n#endif'))
    line='println!("cargo::rerun-if-changed=wmma_window.hpp");'
    patch("build.rs",(line,line+'\n        println!("cargo::rerun-if-changed=prefill_trial.hpp");'))
    patch("src/resident/weights/quant/mod.rs",("mod prompt16;",
        'mod prompt16;\n#[cfg(feature = "wmma-trial")]\nmod prefill_trial;'))
    patch("src/resident/weights/quant/prompt.rs",("        if ge == ue {\n            gate_up16(",
        """        #[cfg(feature = "wmma-trial")]
        let trial = ge == ue && matches!(mode, Routes::Prepared(_)) && tails == [0,0]
            && !g.policy.split_mmq && !g.policy.indexed_mmq
            && prefill_trial::try_gate(g, ge, [weights[0],weights[1]], x, work, q,
                                      (n,tokens), (tiles,pairs))?;
        #[cfg(not(feature = "wmma-trial"))]
        let trial = false;
        if ge == ue && !trial {
            gate_up16("""),
        ("        } else {\n            for (enc, w, y) in [(ge,",
         "        } else if !trial {\n            for (enc, w, y) in [(ge,"))
    patch("src/resident/prompt.rs",("impl Plan {","impl Plan {\n"+(LAB/"capture.inc.rs").read_text(encoding="utf8")))
    for file,field in (("moe/execute.rs","mix_weights"),("reuse.rs","mix")):
        line=f"plan.trace(g, {field}, self.pos, first)?;"
        patch("src/resident/"+file,(line,line+"""
        #[cfg(feature = "wmma-trial")]
        plan.capture(g, l, self.input.floats(0, n * 2048), self.pos, first)?;"""))
    (dst/"experiment.patch").write_text("".join(changes),encoding="utf8")
    for f in (header,trial,dst/"experiment.patch"):
        hashes[str(f.relative_to(dst))]=sha(f)
    (dst/"experiment-sha.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dst",type=Path)
    stage(ap.parse_args().dst)
