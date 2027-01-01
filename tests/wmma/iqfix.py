"""Build native IQ3 FP16 corrections and compact INT8 in a separate opt-in Spud."""
import argparse
import difflib
import json
from pathlib import Path

from overlap_prefill import LAB, stage_overlap, sha


def stage(dst):
    stage_overlap(dst)
    record=dst/"experiment.patch"
    manifest=dst/"experiment-sha.json"
    paths=set(json.loads(manifest.read_text()))
    delta=[record.read_text(encoding="utf8")]
    base=dst/"crates/spud"
    rust="src/resident/weights/quant/"

    def replace(name,edits):
        file=base/name
        before=code=file.read_text(encoding="utf8") if file.exists() else ""
        for a,b in edits:
            if code.count(a)!=1:
                raise ValueError("review "+name+" "+a)
            code=code.replace(a,b,1)
        file.write_text(code,encoding="utf8")
        paths.add(file.relative_to(dst).as_posix())
        delta.extend(difflib.unified_diff(before.splitlines(True),code.splitlines(True),
                                         "overlap/"+name,"iqfix/"+name))

    def source(file):
        return (LAB/file).read_text(encoding="utf8")

    # Include the L0 function bodies unchanged. Do not duplicate standalone controls.
    extra=source("compact.hip")
    marker="namespace compact {"
    if extra.count(marker)!=1:
        raise ValueError("review compact input")
    # The main module already exports an unrelated pack_rows with eight arguments.
    header=source("fair_half.hpp")+"\n"+source("iq_half_fast.hpp")+"\n"+extra[extra.index(marker):].replace(
        "void pack_rows(","void iq3_pack_rows(")
    replace("prefill_trial.hpp",[("#undef IQ_NEXT","#undef IQ_NEXT\n"+header+"\n")])
    replace(rust+"iq3_fp16.rs",[("",source("iq3_fp16.rs"))])
    flag='#[cfg(feature = "wmma-trial")]\n'
    replace(rust+"mod.rs",[("mod prefill_trial;","mod prefill_trial;\n"+flag+"mod iq3_fp16;")])
    select='    let [_, _, kernel] = expert_names(enc).context("no FP16 expert kernel")?;'
    replace(rust+"prompt16.rs",[
        (select,select+'''
    #[cfg(feature = "wmma-trial")]
    let active = iq3_fp16::choose(g, enc, n, tokens, tiles, pairs);
    #[cfg(feature = "wmma-trial")]
    let kernel = active.unwrap_or(kernel);'''),
        ("    )\n}\n\n/// Shorter tiles",'''    )?;
    #[cfg(feature = "wmma-trial")]
    if let Some(selected) = active {
        iq3_fp16::launched(enc, selected, n, tokens);
    }
    Ok(())
}

/// Shorter tiles'''),
    ])
    replace(rust+"prefill_trial.rs",[
        ("    schedule: usize,","    schedule: usize,\n    layout: usize,"),
        ('            schedule: int("SPUD_I8_SCHEDULE",0),',
         '            schedule: int("SPUD_I8_SCHEDULE",0),\n            layout: int("SPUD_I8_LAYOUT",0),'),
        ("    let packed=tokens.div_ceil(16)*64*640;",'''    // IQ3 has no affine offset. Other formats still require the group sum.
    let layout = if matches!(enc, IQ3_XXS | IQ3_S) && opt.schedule == 2 && opt.reuse {
        opt.layout
    } else { 0 };
    let packed=if layout == 2 { tokens * 2176 } else { tokens.div_ceil(16)*64*640 };
    let pack=if layout == 2 { c"iq3_pack_rows" } else { c"tile_pack_vec" };
    let reorder=match layout {
        1 => c"order_sparse",
        2 => c"order_rows",
        _ => c"order_panels",
    };'''),
        ('gpu.grid(c"tile_pack_vec","tile_pack_vec",','gpu.grid(pack,pack.to_str()?,'),
        ('gpu.grid(c"order_panels","order_panels",','gpu.grid(reorder,reorder.to_str()?,'),
        ("    Ok(true)\n}\n\n#[allow(clippy::too_many_arguments)]\nfn prepare(",
         '''    if options().trace {
        eprintln!("i8-prefill launched {kernel:?} tokens={tokens} pairs={n}");
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn prepare(''')
    ])
    record.write_text("".join(delta),encoding="utf8")
    manifest.write_text(json.dumps({k:sha(dst/k) for k in sorted(paths)},indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dst",type=Path)
    stage(p.parse_args().dst)
