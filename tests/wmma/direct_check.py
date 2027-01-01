"""Replay the IQ3 code objects linked into the direct-input executable.

Different instruction schedules remain recorded as different in isa-check.csv.
Check the actual linked functions against all prior bitwise references.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import threading

import numpy as np

from fair import FORMATS, N, P, cases, compare, digest_bytes, load, matrices, metadata, monitor, parse, reader, sha, signatures, time_block, write
from iqfix_series import read
from routed import RoutedDevice


def verify(d):
    enabled=load(d/"dispatch.json")
    if enabled["exe_sha256"]!=sha(d/"spud-prefill.exe"):
        raise ValueError("modified binary")
    for r in read(d/"linked/modules.csv"):
        if Path(r["Path"]).name.startswith(("kernels.","quants.")) and sha(r["Path"])!=r["Hash"].lower():
            raise ValueError("changed module, ISA or metadata")
    isa=read(d/"isa-check.csv")
    checked={"fp_fast_10","fp_fast_12","input_fast_10","input_fast_12","iq3_pack_rows"}
    if len(isa)!=9 or not checked.issubset({r["kernel"] for r in isa}):
        raise ValueError("missing ISA")
    for r in isa:
        if r["equivalent"]=="True":
            continue
        if r["kernel"] not in checked or r["status"]!="different" or r["reason"]!="isa, words":
            raise ValueError("additional differences "+r["kernel"])
    q=d/"linked/quants.hsaco"
    notes=q.with_suffix(".notes").read_text()
    asm=q.with_suffix(".isa").read_text()
    rec=metadata(notes)
    for k in checked:
        b=asm.split("<"+k+">:",1)[1].split("\n\n",1)[0]
        if ("v_wmma_i32_16x16x16_iu8" in b)!=k.startswith("input_fast") or (
                "v_wmma_f32_16x16x16_f16" in b)!=k.startswith("fp_fast"):
            raise ValueError("instruction family "+k)
        if rec[k]["wavefront_size"]!=32 or any(rec[k][x] for x in (
                "vgpr_spill_count","sgpr_spill_count","private_segment_fixed_size")):
            raise ValueError("check resources "+k)
    return q,signatures(notes)


def probe(gpu,kernel,gguf,assets,capture,layer,split,results,log):
    x,groups,inv,header=parse(capture)
    fmt,raw,_=matrices(gguf,assets,layer,inv,header)
    enc=FORMATS[fmt]
    t=len(x)
    if enc not in (10,12) or x.shape!=(t,2048):
        raise ValueError("unsupported input")
    src=gpu.upload(x)
    buffers={"fp":gpu.buf(t*4096),"int8":gpu.buf(t*2176)}
    jobs={"fp":[gpu.kernel("p16_pack_pairs",(t,1),256,src,buffers["fp"],2048,2048,t)],
          "int8":[kernel("iq3_pack_rows",(8,(t+15)//16),512,src,buffers["int8"],2048,t)]}
    ptr=gpu.buf(8*t*1024)
    offset=0
    for desc,pairs,order in groups:
        if not len(desc):
            continue
        g,u=[gpu.upload(np.ascontiguousarray(z[inv[order]])) for z in raw]
        dt,pt=gpu.upload(desc),gpu.upload(pairs)
        n=len(pairs)
        y=P(ptr.value+offset)
        offset+=n*1024
        for key,prefix in [("fp","fp_fast_"),("int8","input_fast_")]:
            jobs[key].append(kernel(prefix+str(enc),(8,len(desc)),128,g,u,buffers[key],y,2048,512,n,t,dt,pt))
    if offset!=8*t*1024:
        raise ValueError("missing pairs")
    src_hash=sha(capture)
    expected=results[src_hash]
    common=dict(fmt=fmt,t=t,layer=layer,split=split,checked=8*t*512,capture_sha256=src_hash)
    for k,seq in jobs.items():
        gpu.call("hipMemset",ptr,255,N(offset))
        gpu.elapsed(seq)
        gpu.check()
        output=gpu.download(ptr,(8*t,512),np.float16)
        if not np.isfinite(output).all() or digest_bytes(output)!=expected[k]:
            raise ValueError(f"linked result changed at {capture} {k}")
    times={k:[] for k in jobs}
    for i in range(6):
        seq=("fp","int8") if i%2==0 else ("int8","fp")
        for k in seq:
            timing=time_block(gpu,jobs[k])
            gpu.check()
            times[k].append(timing["host_us"])
            print(json.dumps(dict(common,mode=k,round=i+1,order="AB" if i%2==0 else "BA",
                                  timing=timing,output_sha256=expected[k]),allow_nan=False),file=log,flush=True)
    gpu.clear()
    a,b=times["fp"],times["int8"]
    ratio,lo,hi,sd=compare(b,a)
    return dict(common,fp_sha256=expected["fp"],int8_sha256=expected["int8"],fp_us=median(a),int8_us=median(b),
                fp_trials=json.dumps(a),int8_trials=json.dumps(b),vs_fixed=ratio,min_ratio=lo,max_ratio=hi,sd=sd,
                same_oracle=True,rounds=6,guard_bytes=256)


def main(root,gguf_py):
    d=root/"direct"
    module,abi=verify(d)
    refs=read(root/"iqfix/fair-linked/fair.csv")
    refs={r["capture_sha256"]:dict(fp=r["fp_sha256"],int8=r["oracle_sha256"])
          for r in refs if r["stage"]=="complete" and r["mode"]=="fp"}
    if len(refs)!=24:
        raise ValueError("oracle coverage")
    out=d/"replay"
    out.mkdir()
    gguf=reader(gguf_py)
    assets=load(root/"unsloth/assets.json")["v35-iq3s"]
    gpu=RoutedDevice(d/"linked/kernels.hsaco")
    handle=P()
    gpu.call("hipModuleLoad",ct.byref(handle),os.fsencode(module))
    gpu.abi.update(abi)
    def kernel(*args):
        gpu.module,base=handle,gpu.module
        try:
            return gpu.kernel(*args)
        finally:
            gpu.module=base
    stop=threading.Event()
    thread=threading.Thread(target=monitor,args=(stop,Path(load(root/"v35.json")["telemetry"]),out),daemon=True)
    thread.start()
    rows=[]
    try:
        with (out/"runs.jsonl").open("x",encoding="utf8") as stream:
            for path,layer,split in cases(root):
                row=probe(gpu,kernel,gguf,assets,path,layer,split,refs,stream)
                rows.append(row)
                print(row["fmt"],row["t"],row["layer"],round(row["vs_fixed"],3),flush=True)
        if len(rows)!=24 or {r["capture_sha256"] for r in rows}!=set(refs):
            raise ValueError("linked replay coverage")
    finally:
        stop.set()
        thread.join(5)
        write(out/"linked.csv",rows)
        gpu.call("hipModuleUnload",handle)
        gpu.close()
    save=dict(exe=sha(d/"spud-prefill.exe"),object=sha(module),records=sha(out/"linked.csv"),
              isa=sha(d/"isa-check.csv"),layers=len(rows),outputs=sum(r["checked"] for r in rows))
    (out/"validated.json").write_text(json.dumps(save,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--gguf-py",type=Path,required=True)
    args=ap.parse_args()
    main(args.root.resolve(),args.gguf_py)
