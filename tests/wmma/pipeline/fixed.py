"""CPU-only error attribution with the exact captured IQ3 expert descriptors.

Only run after time-sensitive measurements. Four existing decompositions are
reused by hash. New rows use the same codebooks, fixed token/expert map and
sample selection. No GPU times or new routed runs are inferred from this.
"""
import argparse
from pathlib import Path

import measure
from fair import cases, reader
from prefill_accuracy import analyse, SPECS
from replay import load, sha
from report import write
from series import read
from weights import checked


def fixed(root, gguf_path, dest):
    source=root/"pipeline/resident-b1/captures.csv"
    cap={r["capture_sha256"]:r for r in read(source)}
    if len(cap)!=16:
        raise ValueError("missing INT8 captures")
    gguf=reader(gguf_path)
    asset=load(root/"unsloth/assets.json")["v35-iq3s"]
    path=Path(asset["path"])
    checked(path,asset["size"],asset["modified_ns"])
    existing=read(Path("docs/results/gfx1201-trial/fixed-prefill.csv"))
    prior={}
    for item in existing:
        prior.setdefault(item["capture_sha256"],[]).append(item)
    specs={int(v["layer"]):v["fmt"] for v in cap.values()}
    if any(fmt not in ("IQ3_S","IQ3_XXS") for fmt in specs.values()):
        raise ValueError(specs)
    # The original helper checks its model/layer mapping against the tensor
    # header. The new tag extends that check to the independent capture layers.
    SPECS["v35-iq3s-pipeline"]=specs
    rows=[]
    for filename,layer,split in cases(root):
        if int(filename.stem.split("-")[1]) not in (473,1435,2060,8192):
            continue
        fingerprint=sha(filename)
        v=cap.pop(fingerprint)
        if int(v["layer"])!=layer or v["split"]!=split:
            raise ValueError("mismatched trace")
        reused=fingerprint in prior
        result=prior[fingerprint] if reused else list(analyse(
            gguf,asset,"v35-iq3s-pipeline",layer,filename))
        for r in result:
            if (r["capture_sha256"]!=fingerprint or r["fmt"]!=v["fmt"]
                    or int(r["tokens"])!=int(v["t"]) or int(r["resident_pairs"])!=int(v["resident_pairs"])):
                raise ValueError("misaligned reference")
            rows.append(dict(r, reused=reused, split=split))
        print(layer,v["fmt"],v["t"],"reused" if reused else "measured",len(result),flush=True)
    if cap or len([r for r in rows if r["stage"]=="gate_up" and r["probe"]=="q8_x"
                   and r["reference"]=="f64"])!=16:
        raise ValueError("missing projections")
    write(dest,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--gguf-py",type=Path,default=Path("F:/AI/llama.cpp/gguf-py"))
    a=p.parse_args()
    dest=a.root/"pipeline/fixed.csv"
    if dest.exists():
        raise FileExistsError(dest)
    fixed(a.root.resolve(),a.gguf_py,dest)
