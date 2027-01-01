"""Keep a new revision's models, profiles and sample sets separate from historical measurements."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from report import load, write

REV="b068eeccbecff93347583944ec4d42bca763b8ce"
QUANTS={"v35-q4":"UD-Q4_K_XL", "v35-iq3s":"UD-IQ3_S"}
PROJECTIONS=("ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight","attn_qkv_gate.weight",
             "ffn_gate_shexp.weight","ssm_out.weight")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def gguf(path, reader):
    st=path.stat()
    obj=reader(path)
    tensors={t.name:[t.type_name,t.shape,t.offset] for t in obj.tensors}
    meta={k:v for k,v in obj.metadata.items() if not k.startswith("tokenizer.") and len(str(v))<3500}
    tok={k:v for k,v in obj.metadata.items() if k.startswith("tokenizer.")}
    tokenizer={k:dict(count=len(v),sha256=digest(json.dumps(v).encode()))
               if isinstance(v,(str,list)) and len(v)>60 else v for k,v in tok.items()}
    with path.open("rb") as f:
        header=digest(f.read(obj.data_start))
    return dict(path=str(path),size=st.st_size,modified_ns=st.st_mtime_ns,header_sha256=header,
                data_start=obj.data_start,tensors=tensors,meta=meta,tokenizer=tokenizer,
                tok_sha=digest(json.dumps(tok,sort_keys=True).encode()),types=obj.by_type())


def audit(root, models):
    store=root/"unsloth"
    repo=load(store/"repo.json")
    if repo["sha"]!=REV or not (store/"verified.txt").is_file():
        raise ValueError("download not verified")
    lfs={p["rfilename"]:p["lfs"] for p in repo["siblings"] if "lfs" in p}
    old=load(root/"assets.json")
    sys.path.insert(0,str(root/"strata-v0.2.44"/"control"/"tools"))
    from gguf_reader import GGUFFile
    shards=[]
    inventory=[]
    results={}
    for key,quant in QUANTS.items():
        name=f"Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"
        first=models/quant/name
        second=first.with_name(name.replace("00001","00002"))
        shards.append(second)
        for path in (first,second):
            meta=lfs[quant+"/"+path.name]
            if path.stat().st_size!=meta["size"]:
                raise ValueError("unexpected size "+path.name)
        row=gguf(first,GGUFFile)
        row["sha256"]=lfs[quant+"/"+first.name]["sha256"]
        row["revision"]=REV
        results[key]=row
        meta=row["meta"]
        dims=[meta.get(k) for k in ("general.architecture","qwen4exp.block_count","qwen4exp.embedding_length",
                                    "qwen4exp.nextn_predict_layers","split.no","split.count")]
        print(key,dims,row["tok_sha"],row["types"],flush=True)
        if dims!=["qwen4exp",41,2048,1,0,2] or not any(n.startswith("blk.40.") for n in row["tensors"]):
            raise ValueError("review target / MTP geometry")
        tok=row["tokenizer"]
        for field in ("tokenizer.ggml.tokens","tokenizer.ggml.merges"):
            if tok[field] != old["q4"]["tokenizer"][field]:
                raise ValueError("new token IDs or merges, do not reuse drafts")
        changes=[k for k in tok.keys()|old["q4"]["tokenizer"].keys() if tok.get(k)!=old["q4"]["tokenizer"].get(k)]
        print(key,"tokenizer differences",sorted(changes),flush=True)
        for group in ("trunk","mtp"):
            for name in PROJECTIONS+("output.weight","token_embd.weight"):
                hits=Counter((v[0],tuple(v[1])) for n,v in row["tensors"].items() if (n==name or n.endswith("."+name))
                             and (n.startswith("blk.40.")==(group=="mtp")))
                for (fmt,shape),number in sorted(hits.items()):
                    inventory.append(dict(model=key,part=group,projection=name,fmt=fmt,shape="x".join(map(str,shape)),
                                          count=number,revision=REV,sha256=row["sha256"],tok_sha=row["tok_sha"]))
    ple=Path(old["ple"]["path"])
    if not shards[0].samefile(shards[1]) or not shards[0].samefile(models.parent/QUANTS["v35-q4"]/shards[0].name):
        raise ValueError("shared second shard not linked")
    shared=gguf(shards[0],GGUFFile)
    if (shared["tensors"]["per_layer_token_embd.weight"][1]!=[128,160003584] or
            shared["meta"]["split.no"]!=1 or shared["meta"]["split.count"]!=2):
        raise ValueError("check shard 2")
    results["v35-second"]=shared
    shared["sha256"]=lfs[QUANTS["v35-q4"]+"/"+shards[0].name]["sha256"]
    q8=gguf(ple,GGUFFile)
    if q8["tensors"]["per_layer_token_embd.weight"][:2]!=["Q8_0",[128,160003584]]:
        raise ValueError("check PLE")
    q8["sha256"]=lfs["engram/"+ple.name]["sha256"]
    results["v35-ple"]=q8
    for k in ("v35-second","v35-ple"):
        print(k,results[k]["types"],results[k]["sha256"],flush=True)
    write(store/"v35-inventory.csv",inventory)
    (store/"assets.json").write_text(json.dumps(results,indent=2),encoding="utf8")


def plan(root,work):
    original=load(root/"plan.json")
    longrun=load(root/"longrun.json")
    dev=load(root/"qa-e4-dev.json")
    cases={}
    for key,quant in QUANTS.items():
        folder=work/quant
        model=str(folder/(quant+"-Q8.spud"))
        for label,baseline in (("auto",original["cases"]["a-q4-auto"]),
                               ("dflash",longrun["cases"]["p1-c-q4"]),
                               ("off",original["cases"]["a-q4-off"])):
            entry=deepcopy(baseline)
            for k in ("pair","side","variant","comparison"):
                entry.pop(k,None)
            cmd=entry["cmd"]
            for flag,path in [("--pack","final"),("--native","trunk.gguf"),("--native-dense-gguf","trunk.gguf")]:
                cmd[cmd.index(flag)+1]=str(folder/path)
            if label=="off":
                # The IQ worker rejects --spec 0. No MTP weights, suffix or lookup proposals.
                cmd[cmd.index("--spec")+1]="2"
                cmd+=["--lookup-max-t","0"]
            entry.update(model=model,tasks=["story","math","code","2k","8k"])
            cases[f"{key}-strata-{label}"]=entry
    for key,quant in QUANTS.items():
        model=str(work/quant/(quant+"-Q8.spud"))
        for label,baseline in (("stock",original["cases"]["b-q4-auto"]),
                               ("auto",longrun["cases"]["p1-b-q4"]),
                               ("q8",dev["cases"]["dev-e4-base"]),
                               ("i8-draft",dev["cases"]["dev-e4-draft"]),
                               ("i8-verify",dev["cases"]["dev-e4-verify"])):
            entry=deepcopy(baseline)
            for k in ("pair","side","variant","comparison"):
                entry.pop(k,None)
            cmd=entry["cmd"]
            cmd[cmd.index("--model")+1]=model
            scope="auto" if label in ("stock","auto") else "q8"
            cmd[cmd.index("--environment")+1]=key+"-"+scope
            if scope=="q8":
                cmd[0]=str(root/"spud-codes.exe")
            if label.startswith("i8-"):
                entry["code_probe"]="i8"
            entry.update(model=model,tune=label in ("stock","q8"),tasks=["story","math","code","2k","8k"])
            cases[f"{key}-spud-{label}"]=entry
    out=dict(cli=original["cli"],telemetry=original["telemetry"],cases=cases)
    (root/"v35.json").write_text(json.dumps(out,indent=2),encoding="utf8")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--models",type=Path)
    ap.add_argument("--work",type=Path)
    args=ap.parse_args()
    if args.models:
        audit(args.root,args.models)
    if args.work:
        plan(args.root,args.work)
