"""Run complete all-slab L0 replays, preserving both FP16 and native IQ3/Q4/Q5."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import threading

from batches import Linked, P, bind, check_isa, metadata, probe, reader, signatures
from replay import load, monitor, sha
from report import write


def extra(code):
    return ["iq_wide","iq_lut"] if code in (10,12) else [
        "affine_raw","affine_trial","affine_wide","affine_share","affine_wshare"]


def attach(gpu,path,prefix):
    notes=path.with_suffix(".notes").read_text()
    asm=path.with_suffix(".isa").read_text()
    module=P()
    indices=signatures(notes)
    gpu.call("hipModuleLoad",ct.byref(module),os.fsencode(path))
    gpu.extra.append(module)
    for name,m in metadata(notes).items():
        if not name.startswith(prefix):
            continue
        body=asm.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        i8=body.count("v_wmma_i32_16x16x16_iu8")
        if (not i8 or m["wavefront_size"]!=32 or m["vgpr_spill_count"] or m["sgpr_spill_count"] or
                m["private_segment_fixed_size"] or "scratch_load" in body or "scratch_store" in body):
            raise ValueError("inspect "+name)
        rec=dict(name=name,module_sha256=sha(path),vgpr=m["vgpr_count"],spill=0,
                 lds=m["group_segment_fixed_size"],wave=32,wmma_int=i8,
                 wmma_fp16=body.count("v_wmma_f32_16x16x16_f16"),
                 wmma_bf16=body.count("v_wmma_f32_16x16x16_bf16"))
        gpu.lookup[name]=(module,indices[name],rec)
        yield rec


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--name",required=True)
    parser.add_argument("--linked-retest",action="store_true")
    parser.add_argument("--gguf-py",type=Path,required=True)
    args=parser.parse_args()
    lab=args.root/"intpref"
    current=args.root/"sharedpref"
    measured=args.root/"overlap" if args.linked_retest else current
    out=measured/args.name
    out.mkdir()
    gpu=Linked(check_isa(measured/"linked"))
    gguf=reader(args.gguf_py)
    assets=load(args.root/"unsloth"/"assets.json")
    event=threading.Event()
    mon=threading.Thread(target=monitor,args=(event,Path(load(args.root/"v35.json")["telemetry"]),out),daemon=True)
    mon.start()
    results=[]
    try:
        bind(lab/"composite",gpu)
        records=[]
        iq=measured/"linked"/"quants.hsaco" if args.linked_retest else current/"next"/"iq_next.co"
        records.extend(attach(gpu,iq,("iq_wide_","iq_lut_")))
        records.extend(attach(gpu,current/"next"/"share.co","affine_"))
        write(out/"isa.csv",records)
        with (out/"runs.jsonl").open("x",encoding="utf8") as trace:
            for is_check in (False,True):
                for model in ("iq3s","q4"):
                    if args.linked_retest and model=="q4" and is_check:
                        continue
                    data=assets["v35-"+model]
                    layers=[0,10] if model=="iq3s" else [0,24]
                    folder=lab/("capture-"+model)/"capture"
                    lengths=[473,1435,3022,5129]
                    if is_check:
                        layers=[7,39] if model=="iq3s" else [23,39]
                        folder=lab/("independent-"+model)/"capture"
                        lengths=[2060,8192]
                    if args.linked_retest and model=="q4":
                        layers=[0]
                        lengths=[473]
                    for t in lengths:
                        for layer in layers:
                            path=folder/f"prefill-{t}-{layer}.bin"
                            rows=probe(gpu,gguf,path,data,layer,trace,extended=extra)
                            if model=="q4":
                                outputs={r["mode"]:r["output_sha256"] for r in rows}
                                if (outputs["affine_trial"]!=outputs["affine_share"] or
                                        outputs["affine_wide"]!=outputs["affine_wshare"]):
                                    raise ValueError("LDS staging changed a result")
                            print(model,t,layer,[(r["mode"],round(r["vs_fp"],3)) for r in rows],flush=True)
                            results.extend(dict(z,check=is_check) for z in rows)
    finally:
        gpu.close()
        event.set()
        mon.join(5)
        write(out/"batches.csv",results)


if __name__=="__main__":
    main()
