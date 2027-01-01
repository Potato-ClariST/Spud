"""Stage a separate shared Q8 experiment. Original trial and release stay intact."""
import argparse
import difflib
import json
from pathlib import Path
import subprocess

from isolated_prefill import LAB, stage
from replay import sha


def shared(dst):
    stage(dst)
    patch = LAB/"share_panel.patch"
    cmd = ["git","apply","--directory="+dst.as_posix(),str(patch)]
    subprocess.run(cmd[:2]+["--check"]+cmd[2:], check=True)
    subprocess.run(cmd, check=True)
    record = dst/"experiment.patch"
    delta = [record.read_text(encoding="utf8"),patch.read_text(encoding="utf8")]
    root = dst/"crates/spud"
    def edit(name, changes):
        path = root/name
        before = contents = path.read_text(encoding="utf8")
        for old,new in changes:
            if contents.count(old)!=1:
                raise ValueError("stale patch "+name)
            contents=contents.replace(old,new)
        path.write_text(contents,encoding="utf8")
        delta.extend(difflib.unified_diff(before.splitlines(True),contents.splitlines(True),
                                         "trial/"+name,"shared/"+name))
    edit("prefill_trial.hpp",[
        ("#undef EXPERT","EXPERT(10,header,0,true,false,Native)\n"
                         "EXPERT(12,header,0,true,false,Native)\n#undef EXPERT"),
    ])
    edit("src/resident/weights/quant/prefill_trial.rs",[
        ("    ahead4: bool,","    ahead4: bool,\n    header3: bool,"),
        ('ahead4: name=="iq4ahead",','ahead4: name=="iq4ahead",\n'
          '            header3: std::env::var("SPUD_I8_HEADER").as_deref()==Ok("1"),'),
        ('        IQ3_XXS if opt.iq3 =>',
         '        IQ3_XXS if opt.iq3 && opt.header3 => Some((1,c"plan_header_10_0")),\n'
         '        IQ3_S if opt.iq3 && opt.header3 => Some((2,c"plan_header_12_0")),\n'
         '        IQ3_XXS if opt.iq3 =>'),
        # Repeated packing is an explicit control only. A panel cannot survive
        # cross-tile interleaving in the alternate reuse.rs execution path.
        ('    let valid=nt>0', '    let valid=(!opt.reuse || cache.is_some()) && nt>0'),
    ])
    record.write_text("".join(delta),encoding="utf8")
    manifest=dst/"experiment-sha.json"
    files=[dst/f if (dst/f).is_file() else root/f for f in json.loads(manifest.read_text())]
    manifest.write_text(json.dumps({p.relative_to(dst).as_posix():sha(p) for p in files},
                                   indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dst",type=Path)
    shared(ap.parse_args().dst)
