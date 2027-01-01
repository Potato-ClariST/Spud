"""Reuse the frozen 2K/8K greedy requests to compare MTP-2 with speculation off."""
import argparse
import os
from pathlib import Path
import subprocess
import time

import measure
import q4
from replay import load, save, sha, spud
from report import write
from series import check_launches, verify

TOPICS = ("warm","2k","8k")


def configure(dest, settings):
    for k in list(os.environ):
        if k.startswith("SPUD_"):
            del os.environ[k]
    os.environ.update(settings, LOCALAPPDATA=str(dest/"private"))


def optimize(dest, cfg, info):
    configure(dest, info["env"])
    settings = info["cmd"]
    args = [settings[0], "optimize", *settings[4:], "--ctx","262144","--kv-v","q8","--suite",
            "--gpu-experts", str(info["placement"]), "--threads","8","--prefill-chunk","4096",
            "--ple-queue-depth","64","--min-gpu-margin-mib","512"]
    save(dest/"pin-cmd.json", dict(cmd=args, start=time.time(), env=info["env"]))
    with (dest/"pin.log").open("xb") as log, (dest/"pin.json").open("xb") as data, q4.sensors(cfg,dest):
        proc = subprocess.run(args,stdout=data,stderr=log)
    proc.check_returncode()


def run(root, name):
    cfg = load(root/"v35.json")
    lab = root/"pipeline"
    verify(lab/"p3")
    iq = name=="p3"
    base = lab/name
    dest = base/"greedy-off"
    (dest/"private").mkdir(parents=True)
    rows=[]
    for arm in "AF":
        src = base/"speed"/("speed-3-"+arm)
        original = load(src/"run.json")
        ref = load(src/"show.json")
        case = dict(original,cmd=list(original["cmd"]),stage="quality-only",profile=True,expected_mode="off",
                    tasks=list(TOPICS),placement=3200 if iq else 2112, recorder_sha256=sha(__file__))
        case["cmd"][7]="pipeline-"+name+"-off"
        case["cmd"].append("--no-mtp")
        if sha(case["cmd"][0])!=case["exe_sha256"] or ref["speculation"]!="mtp-2":
            raise ValueError("different baseline")
        if arm=="A":
            optimize(dest,cfg,case)
        configure(dest,case["env"])
        out = dest/arm
        out.mkdir()
        inputs = load(src/"inputs.json")
        requests = [(k,inputs[k]["body"],inputs[k]["ids"]) for k in TOPICS]
        if any(b["temperature"]!=0 for k,b,ids in requests if k!="warm"):
            raise ValueError("non-greedy request")
        save(out/"inputs.json",{k:inputs[k] for k in TOPICS})
        case["start_unix"]=time.time()
        save(out/"run.json",case)
        with q4.sensors(cfg,out):
            spud(case["cmd"],out,requests,case,case["round"])
        current=load(out/"show.json")
        if current["speculation"]!="off" or current["profile_status"]!="applied":
            raise ValueError("speculation not disabled")
        need=[] if arm=="A" else ["mixed","hc","hcdown","scan","conv"] + (
              ["q5_in","q5_out","q5_in_full","q5_out_full"] if iq else [])
        check_launches(out,dict(settings=case["env"],need_slots=need))
        for k in TOPICS[1:]:
            a,b=(load(f/(k+".json")) for f in (src,out))
            if any(a[m]!=b[m] for m in ("input_sha256","request_sha256","exe_sha256","prompt","output_limit")):
                raise ValueError("input mismatch")
            for sample,mode in ((a,"mtp-2"),(b,"off")):
                m=sample["worker"]
                if (sample["exclusions"] or not m["greedy"] or m["cached"] or m["speculation"]!=mode or
                        m["gpu_experts"]!=case["placement"] or not sample.get("tokens_sha256")):
                    raise ValueError("invalid live state")
            if not a["worker"].get("mtp") or b["worker"].get("mtp"):
                raise ValueError("verification mismatch")
            diff = " ".join(k for k,v in ref["settings"].items() if v!=current["settings"].get(k))
            row=dict(arm=arm,task=k,prompt=b["prompt"],reference=src.name,config_mismatch=bool(diff),
                     different_fields=diff,input_sha256=b["input_sha256"],request_sha256=b["request_sha256"],
                     exe_sha256=b["exe_sha256"],ref_id=a["tokens_sha256"],off_id=b["tokens_sha256"],
                     ref_count=a["generated"],off_count=b["generated"],same_ids=a["tokens_sha256"]==b["tokens_sha256"],
                     same_answer=a["answer_sha256"]==b["answer_sha256"],placement=case["placement"],
                     ref_profile=ref["profile_key"],off_profile=current["profile_key"])
            rows.append(row)
            print(name,arm,k,"matching ids",row["same_ids"],"settings",diff,flush=True)
        write(dest/"results.csv",rows)
    save(dest/"complete.json",dict(done=time.time(), summary=sha(dest/"results.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("tag",choices=("p3","q4"))
    args=p.parse_args()
    run(args.root.resolve(),args.tag)
