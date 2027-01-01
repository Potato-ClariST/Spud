"""Complete isolated INT8 prefill, common activation pack, FP16 controls and runtime replay."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from bench import error, metadata, read, reader
from code_bench import activation_sample, time_block, weight_sample
from device import Device, N
from panels import FORMATS, shapes
from replay import load, save, sha
from report import write
from reuse import half_route
from tile_dispatch import Q8_TILES, Projection, buffer_bytes, launch_plan, select

# One each of 11 formats, plus Q5/Q8 attention, a short-K down projection,
# and a dense Muse projection. No task text, answers or gate inputs.
CASES=(0,1,3,4,5,9,10,11,14,16,18,23,24,27,28,34)
BUNDLES=(0,1,4,9,10,11,23,24,27,28)


def isa(folder):
    code=(folder/"tiles.isa").read_text()
    info={}
    for name,m in metadata((folder/"tiles.notes").read_text()).items():
        if not name.startswith(("tile_", "reuse_lds_", "p16_", "reuse_half_", "pack_dot")):
            continue
        body=code.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        n=body.count("v_wmma_i32_16x16x16_iu8")
        f=body.count("v_wmma_f32_16x16x16_f16")
        dot=body.count("v_dot4")
        spill=m["vgpr_spill_count"]+m["sgpr_spill_count"]
        scratch=body.count("scratch_load")+body.count("scratch_store")
        if name.startswith("tile_") and not name.startswith("tile_pack"):
            if not n or f or dot or m["wavefront_size"]!=32:
                raise ValueError(f"unexpected instruction family in {name}: {n}, {f}, {dot}")
        info[name]=dict(kernel=name, wmma_i8=n,wmma_half=f, dot4=dot, wave=m["wavefront_size"],
                        vgpr=m["vgpr_count"],sgpr=m["sgpr_count"],lds=m["group_segment_fixed_size"],
                        private=m["private_segment_fixed_size"],spills=spill,scratch_ops=scratch,
                        barrier_ops=body.count("s_barrier"),permutes=body.count("ds_bpermute"),
                        reads=body.count("global_load"),lds_reads=body.count("ds_load"))
    expected={f"tile_{m}_{q}" for m in Q8_TILES for q in FORMATS.values()}|{"tile_pack","tile_pack_ds","tile_pack_vec"}
    if expected-info.keys():
        raise ValueError(f"missing kernels: {expected-info.keys()}")
    write(folder/"tiles-isa.csv",list(info.values()))
    print("tile kernels",len(expected),"spills",[name for name in sorted(expected)
          if info[name]["spills"] or info[name]["scratch_ops"]],flush=True)
    return info


def verify_pack(panels, packed, stored):
    # One panel is 32 lanes of (8 low,8 high) followed by 16 scales and 16 group sums.
    n,k,_=packed.shape
    a=panels[:,:,:512].view("i1").reshape(k,-1,2,16,2,8)
    q=a.transpose(1,3,0,4,2,5).reshape(-1,k,32)
    factors=panels[:,:,512:].copy().view("<f4").reshape(k,-1,2,16).transpose(1,3,0,2).reshape(-1,k,2)
    ds=packed[:,:,:4].copy().view("<f2").astype("f4")
    exact=packed[:,:,4:].view("i1").sum(axis=-1,dtype="i4").astype("f4")*ds[:,:,0]
    if (not np.array_equal(q[:n],packed[:,:,4:].view("i1"))
            or not np.array_equal(factors[:n,:,0],ds[:,:,0])
            or not np.array_equal(factors[:n,:,1],ds[:,:,1] if stored else exact)
            or np.any(q[n:]) or np.any(factors[n:])):
        raise ValueError("tile pack differs from Q8_1 or unmasked tail")
    diff=abs(exact-ds[:,:,1])
    return dict(groups=exact.size, sum_changes=int(np.count_nonzero(diff)), max_sum_delta=float(diff.max()))


@dataclass
class Weights:
    tensor: str
    fmt: str
    k: int
    r: int
    raw: np.ndarray
    original: np.ndarray
    decoded: np.ndarray
    offsets: np.ndarray
    stats: dict

    def projection(self,t):
        return Projection(FORMATS[self.fmt],self.k,self.r,t)


def weights(gpu,asset,name,gguf):
    fmt,r,k,raw,original=read(asset,name,gguf)
    stats,decoded,_,offsets=weight_sample(gpu,name,FORMATS[fmt],raw,original)
    stats.update(weight_sha256=hashlib.sha256(raw).hexdigest())
    return Weights(name,fmt,k,r,raw,original,decoded,offsets,stats)


def run(gpu,info,context,matrices,t,rev,plan,bundle=False):
    specs=[m.projection(t) for m in matrices]
    spec=specs[0]
    if not all(p.valid() and (p.k,p.t)==(spec.k,spec.t) for p in specs):
        raise ValueError("mismatched shapes")
    k=spec.k
    x=np.random.default_rng(context["seed"]+t).standard_normal((t,k),dtype="f4")
    x[0,:32]=0
    # Explicit ties, zero groups and non-tile-aligned end tokens.
    x[1,:32]=np.tile(np.array([127.,-0.5,0.5,0.],dtype="f4"),8)
    src=gpu.upload(x)
    w=[gpu.upload(m.raw) for m in matrices]
    y=[gpu.buf(4*t*p.r) for p in specs]
    cap=max(buffer_bytes(spec,i) for i in ("half","q8"))
    work=gpu.buf(cap)
    tiles=(t+15)//16
    orig=gpu.kernel("pack_dot",(t*k//256,1),256,src,work,k)
    gpu.elapsed([orig])
    packed=gpu.download(work,(t,k//32,36),np.uint8)
    ix=np.unique(np.r_[0:min(t,16),t//2,t-1])
    chk,exact,_,ds=activation_sample(x[ix],packed[ix])
    sums=exact.reshape(len(ix),-1,32).sum(-1)
    refs=[]
    for m in matrices:
        target=exact@m.decoded.T
        alt=target+(ds-sums)@m.offsets[:,::32].T
        refs.append(dict(q8=target,ds=alt,half=x[ix].astype("f8")@m.original.T))
    packers={}
    packtimes={}
    for tag in ("tile_pack","tile_pack_ds","tile_pack_vec"):
        segment=256 if tag=="tile_pack_vec" else 32
        p=gpu.kernel(tag,(k//segment,tiles),512,src,work,k,t)
        gpu.elapsed([p])
        check=verify_pack(gpu.download(work,(k//32,tiles,640),np.uint8),packed,tag.endswith("ds"))
        packers[tag]=p
        packtimes[tag]=time_block(gpu,[p])
    hp=gpu.kernel("p16_pack",((t*k+2047)//2048,1),256,src,work,k,k,t)
    packtimes["p16_pack"]=time_block(gpu,[hp])
    packtimes["pack_dot"]=time_block(gpu,[orig])
    gpu.check()
    meta=dict(context,**chk,**check, shapes=[s.key for s in specs],
              tensors=[m.tensor for m in matrices], fmt=matrices[0].fmt, k=k,r=spec.r,t=t,
              input_sha256=hashlib.sha256(x).hexdigest(), weights=[m.stats for m in matrices],
              group_size=len(matrices))
    # A single scratch extent can hold either representation. Do not issue
    # a pack for the same activation twice, except the explicit cost control.
    def jobs(modes):
        return launch_plan(gpu,specs,modes,src,work,cap,w,y,half_route)
    def uniform(m):
        return jobs([m]*len(specs))
    candidates={"half":uniform("half")}
    control=[orig]+[gpu.kernel(f"reuse_lds_{s.q}",(s.r//64,(t+127)//128),256,b,work,out,k,s.r,t)
                    for s,b,out in zip(specs,w,y)]
    candidates["lds"]=control
    for mode in Q8_TILES:
        if all(not (info[f"tile_{mode}_{s.q}"]["spills"] or info[f"tile_{mode}_{s.q}"]["scratch_ops"])
               for s in specs):
            candidates[mode]=uniform(mode)
    primary=next((m for m in Q8_TILES if m in candidates),None)
    if not primary:
        raise ValueError(f"no register-resident tile {spec.q}")
    candidates["scalar"]=[packers["tile_pack"],*candidates[primary][1:]]
    if spec.q in (4,5):
        candidates["stored"]=[packers["tile_pack_ds"],*candidates[primary][1:]]
    if bundle:
        candidates["repack"]=[j for c in candidates[primary][1:] for j in (packers["tile_pack_vec"],c)]
        candidates["mixed_control"]=jobs(["half",primary])
    dispatch=None
    if plan is not None:
        dispatch=select(specs,plan,enabled=True,device=gpu.name,module=context["module"],capacity=cap)
        candidates["dispatch"]=jobs(dispatch)
    if bundle:
        candidates={key:v for key,v in candidates.items() if key in
                    ("half","lds",primary,"repack","dispatch","mixed_control","compact","scalar")}
    out={}
    for mode,chain in (reversed(candidates.items()) if rev else candidates.items()):
        for dest,s in zip(y,specs):
            gpu.call("hipMemset",dest,255,N(4*t*s.r))
        gpu.elapsed(chain)
        gpu.check()
        if mode=="dispatch":
            targets=["half" if m=="half" else "q8" for m in dispatch]
        elif mode=="mixed_control":
            targets=["half","q8"]
        else:
            targets=[{"stored":"ds","half":"half"}.get(mode,"q8")]*len(specs)
        checks=[]
        for dest,s,ref,target in zip(y,specs,refs,targets):
            v=gpu.download(dest,(t,s.r))
            if not np.isfinite(v).all():
                raise ValueError(f"nonfinite or unwritten {mode} {s.key}")
            sample=v[ix,:64]
            checks.append(dict(output_sha256=hashlib.sha256(v).hexdigest(), elements=v.size,
                               numeric=error(sample,ref[target]), vs_q8=error(sample,ref["q8"]),
                               vs_original=error(sample,ref["half"]), target=target))
        measures=[j for j in chain if j.name not in packtimes]
        pack=[j for j in chain if j.name in packtimes]
        if len(pack)==1:
            gpu.elapsed(pack)
            solo=time_block(gpu,measures)
        else:
            solo=None
        full=time_block(gpu,chain)
        gpu.check()
        footprint=max(36*t*k//32 if j.name=="pack_dot" else
                      buffer_bytes(spec,"half" if j.name=="p16_pack" else "q8") for j in pack)
        out[mode]=dict(meta,mode=mode,primary=primary,dispatch=dispatch if mode=="dispatch" else None,
                       kernel=[m.name for m in measures],pack=[p.name for p in pack],
                       pack_us=[packtimes[p.name]["host_us"] for p in pack],checks=checks,
                       scratch_bytes=footprint,blocks_per_cu=[m.blocks_per_cu for m in measures],
                       full=full,solo=solo,pack_times=packtimes if mode=="half" else None)
    gpu.clear()
    for row in out.values():
        # The stored-sum diagnostic is expected to differ, and is excluded from dispatch.
        row["identical"]=all(item["output_sha256"]==out["half" if item["target"]=="half" else "lds"]
                             ["checks"][i]["output_sha256"] for i,item in enumerate(row["checks"]))
        if row["mode"]=="dispatch" and not row["identical"]:
            raise ValueError("dispatched output not identical to the selected controls")
        yield row

def input_rows(folder, names):
    sets=[]
    for n in names:
        with (folder/(n+".jsonl")).open(encoding="utf8") as f:
            table={}
            for line in f:
                v=json.loads(line)
                key=(v["id"],v["t"],v["group_size"],v["mode"])
                if key in table:
                    raise ValueError(f"duplicate measurement {key}")
                table[key]=v
            sets.append(table)
    if not sets or not sets[0] or any(s.keys()!=sets[0].keys() for s in sets):
        raise ValueError("different case coverage")
    for key in sets[0]:
        series=[s[key] for s in sets]
        first=series[0]
        if any(any(v[k]!=first[k] for k in ("input_sha256","module","weights","checks","dispatch","device"))
               for v in series):
            raise ValueError(f"replay drift {key}")
    return sets


def fit(folder,names):
    if len(set(names)) != len(names) or len(names)<2:
        raise ValueError("need distinct measurements in both orders")
    sets=input_rows(folder,names)
    points=defaultdict(list)
    policies=set()
    for key,a in sets[0].items():
        policies.add((a["module"],a["device"]))
        if key[-1] not in Q8_TILES or a["group_size"]!=1 or a["phase"]!="fit":
            continue
        if {s[key]["reverse"] for s in sets}!={True,False}:
            raise ValueError("fit needs both orders")
        half=(*key[:-1],"half")
        if any(not s[key]["identical"] or s[key]["full"]["host_us"]>=s[half]["full"]["host_us"]
               or s[key]["solo"]["host_us"]>=s[half]["solo"]["host_us"] for s in sets):
            continue
        def duration(k,m):
            return median(s[k][m]["host_us"] for s in sets)
        p=dict(mode=key[-1],q8=duration(key,"solo"),half=duration(half,"solo"),
               full_us=duration(key,"full"),half_us=duration(half,"full"),
               q8_pack=median(s[key]["pack_us"][0] for s in sets),
               half_pack=median(s[half]["pack_us"][0] for s in sets))
        points[a["shapes"][0]].append(p)
    if len(policies)!=1:
        raise ValueError("different calibration binaries/devices")
    module,device=policies.pop()
    target=folder/"development-plan.json"
    if target.exists():
        raise FileExistsError("preserve calibration")
    plan=dict(device=device,module=module,arch="gfx1201",wave=32,precision="native-q8-codes",
              data={n:sha(folder/(n+".jsonl")) for n in names},
              points={k:min(v,key=lambda p:p["full_us"]) for k,v in points.items()})
    save(target,plan)
    print("calibrated experimental shapes",len(plan["points"]),sha(target),flush=True)


def summary(folder,names,label):
    sets=input_rows(folder,names)
    out=[]
    for key,a in sets[0].items():
        samples=[s[key] for s in sets]
        def times(k):
            return [s[(*key[:-1],k)]["full"]["host_us"] for s in sets]
        full=times(key[-1])
        solo=[v["solo"]["host_us"] for v in samples if v["solo"]]
        row={k:a[k] for k in ("phase","id","model","fmt","r","k","t","mode","primary","group_size",
                               "scratch_bytes","checked_activation","sum_changes","max_sum_delta","identical",
                               "input_sha256","module")}
        row.update(kernels=" + ".join(a["kernel"]),packers=" + ".join(a["pack"]),
                   blocks_per_cu=min(a["blocks_per_cu"]),dispatch=" + ".join(a["dispatch"] or []),
                   checked_outputs=sum(v["elements"] for v in a["checks"]),
                   checked=sum(v["numeric"]["checked"] for v in a["checks"]),
                   max_abs=max(v["numeric"]["max_abs"] for v in a["checks"]),
                   rel_l2=max(v["numeric"]["rel_l2"] for v in a["checks"]),
                   rel_l2_q8=max(v["vs_q8"]["rel_l2"] for v in a["checks"]),
                   rel_l2_source=max(v["vs_original"]["rel_l2"] for v in a["checks"]),
                   trials=len(full),solo_us=median(solo) if solo else None,
                   pack_us=median(sum(v["pack_us"]) for v in samples),
                   full_us=median(full),full_min_us=min(full),full_max_us=max(full),
                   full_trials_us=json.dumps(full))
        for other in ("half","lds","single","one","full","narrow","compact","repack","scalar"):
            if (*key[:-1],other) not in sets[0]:
                continue
            ratios=[x/y for x,y in zip(times(other),full)]
            for name,fn in (("",median),("min_",min),("max_",max)):
                row[name+"vs_"+other]=fn(ratios)
        if solo:
            ratios=[s[(*key[:-1],"half")]["solo"]["host_us"]/u for s,u in zip(sets,solo)]
            row["solo_vs_half"]=median(ratios)
        out.append(row)
    write(folder/("tiles-"+label+".csv"),out)
    print(label,len(out),"rows",len(sets),"observations per row")
    for m in dict.fromkeys(x["mode"] for x in out):
        rows=[x for x in out if x["mode"]==m]
        print(m,len(rows),"nonidentical",sum(not x["identical"] for x in rows),
              "max relative L2 vs oracle",max(x["rel_l2"] for x in rows),
              "FP16 time divided by mode",median(x["vs_half"] for x in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--gguf-py",type=Path)
    parser.add_argument("--action",choices=["isa","fit","summary","run"],required=True)
    parser.add_argument("--name")
    parser.add_argument("--runs",nargs="+")
    parser.add_argument("--phase",choices=["fit","check","edge"],default="fit")
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--include",type=int,nargs="+")
    args=parser.parse_args()
    folder=args.folder
    if args.action=="fit":
        return fit(folder,args.runs)
    if args.action=="summary":
        return summary(folder,args.runs,args.phase)
    info=isa(folder)
    if args.action=="isa":
        return
    if not args.name or not args.gguf_py:
        parser.error("supply run name and GGUF reader")
    module=sha(folder/"tiles.co")
    plan=load(folder/"development-plan.json") if args.phase=="check" else None
    if plan and (plan["module"]!=module or any(sha(folder/(n+".jsonl"))!=h for n,h in plan["data"].items())):
        raise ValueError("stale development calibration")
    assets=load(folder.parent/"assets.json")
    assets.update(load(folder.parent/"unsloth"/"assets.json"))
    all_shapes=list(shapes(assets))
    ids=args.include or ((0,1,3,9,28) if args.phase=="edge" else CASES)
    sizes=(17,511,513) if args.phase=="edge" else (512,2048)
    seed=dict(fit=15831,check=915284,edge=208899)[args.phase]
    groups=[(i,False) for i in ids]
    if args.phase=="check":
        groups.extend((i,True) for i in ids if i in BUNDLES)
    gguf=reader(args.gguf_py)
    gpu=Device(folder/"tiles.co")
    try:
        if "9070 XT" not in gpu.name:
            raise ValueError("unexpected lab device")
        context=dict(seed=seed,module=module,device=gpu.name,phase=args.phase,reverse=args.reverse,
                     policy_sha256=sha(folder/"development-plan.json") if plan else None)
        with (folder/(args.name+".jsonl")).open("x",encoding="utf8") as dst:
            for i,bundle in (reversed(groups) if args.reverse else groups):
                model,name=all_shapes[i]
                source=assets[model]
                matrices=[weights(gpu,source,name,gguf)]
                if bundle:
                    other=name.replace(".ffn_gate_",".ffn_up_")
                    if other==name or other not in source["tensors"]:
                        raise ValueError("missing paired up projection")
                    matrices.append(weights(gpu,source,other,gguf))
                print(i,model,name,len(matrices),flush=True)
                for t in (reversed(sizes) if args.reverse else sizes):
                    for row in run(gpu,info,dict(context,id=i,model=model),matrices,t,args.reverse,plan,bundle):
                        print(json.dumps(row,allow_nan=False),file=dst,flush=True)
    finally:
        gpu.close()


if __name__=="__main__":
    main()
