"""Verify identical machine-code ranges when packaging common attention kernels."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
from session import sha, write


def symbols(image):
    llvm=Path(os.environ["ROCM_PATH"])/"lib/llvm/bin/llvm-readelf.exe"
    text=subprocess.check_output([llvm,"-W","-S","-s",image],encoding="utf8")
    section=re.search(r"\[\s*(\d+)\]\s+\.text\s+PROGBITS\s+(\w+)\s+(\w+)\s+(\w+)",text)
    if not section:
        raise ValueError("missing text")
    index=section[1]
    start,offset,size=[int(x,16) for x in section.groups()[1:]]
    data=image.read_bytes()
    if size+offset>len(data):
        raise ValueError("incomplete text")
    funcs={}
    for addr,length,sym in re.findall(
            r"\d+:\s+(\w+)\s+(\d+)\s+FUNC\s+GLOBAL\s+\S+\s+"+index+r"\s+(\w+)",text):
        if not sym.startswith(("gqa_shared_", "gqa_split_")):
            continue
        pos=int(addr,16)-start
        end=pos+int(length)
        if not 0<=pos<end<=size:
            raise ValueError("out of bounds "+sym)
        block=data[pos+offset:end+offset]
        if funcs.setdefault(sym,block)!=block:
            raise ValueError("ambiguous "+sym)
    return funcs


def main(destination):
    files=dict(s3=Path("target/agent-packing/shared/v07/trial.hsaco"),
               guarded=Path("target/lab-guarded-v01/module/trial.hsaco"),
               split=Path("target/lab-split-01/trial.hsaco"))
    root=Path("crates/spud/kernels/shared")
    common="\n".join((root/f"gqa/{h}.hpp").read_text() for h in ("gqa","ops"))
    staged=files["split"].with_name("gqa.hpp").read_text()
    extension=(root/"split/listed.hpp").read_text()
    if (common!=files["guarded"].with_name("gqa.hpp").read_text() or
            not staged.startswith(common) or staged[len(common):].strip()!=extension.strip()):
        raise ValueError("staged and shared sources differ")
    tables={tag:symbols(f) for tag,f in files.items()}
    rows=[]
    for symbol in ("gqa_shared_d128_tile","gqa_shared_d256_stash","gqa_shared_list256_pack"):
        for tag in files:
            block=tables[tag][symbol]
            same=block==tables["split"][symbol]
            expected=not (tag=="s3" and symbol=="gqa_shared_list256_pack")
            if same!=expected:
                raise ValueError(f"unexpected symbol difference {tag}/{symbol}")
            rows.append(dict(image=tag,module_sha256=sha(files[tag]),kernel=symbol,length=len(block),
                             code_sha256=hashlib.sha256(block).hexdigest(),matches_split=same))
    write(destination,rows)
    print(len(rows),"symbol ranges verified")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
