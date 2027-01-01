"""Replay fixed development expert IDs with independent activation inputs. No live inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import numpy as np

from bench import error,metadata,reader
from code_bench import activation_sample,time_block
from device import Device,N,P
from panels import FORMATS,shapes
from replay import load,sha
from report import write
from tiles import verify_pack


def signatures(notes):
    result={}
    for section in re.split(r"(?m)^  - \.args:",notes)[1:]:
        name=re.search(r"(?m)^    \.name:\s+([\w.]+)",section)
        if name:
            kinds=re.findall(r"\.size:\s+(\d+)\s+\.value_kind:\s+(\w+)",section)
            result[name[1]]=[(int(s),k) for s,k in kinds if not k.startswith("hidden_")]
    return result


class RoutedDevice(Device):
    def __init__(self,path):
        self.abi=signatures(path.with_suffix(".notes").read_text())
        super().__init__(path)

    def kernel(self,name,grid,threads,*args):
        supplied=[(8,"global_buffer") if isinstance(a,P) else (4,"by_value") for a in args]
        if supplied!=self.abi.get(name):
            raise ValueError(f"argument mismatch for {name}: {supplied} vs {self.abi.get(name)}")
        return super().kernel(name,grid,threads,*args)


def descriptors(route):
    if route.ndim!=2 or route.shape[1]!=8 or len(route)==0 or len(route)>=2**24:
        raise ValueError("bad route dimensions")
    if (np.diff(np.sort(route,axis=1),axis=1)==0).any():
        raise ValueError("duplicate expert for token")
    ids=route.reshape(-1)
    order=np.argsort(ids,kind="stable")
    pairs=(((order//8)<<8) | (order%8)).astype("<u4")
    counts=np.bincount(ids,minlength=256)
    tiles=[]
    start=0
    for slot,count in enumerate(counts):
        for i in range(0,int(count),64):
            tiles.append((slot,start+i,min(int(count)-i,64)))
        start+=int(count)
    return np.asarray(tiles,dtype="<u4"),pairs,counts


def assembly(folder):
    code=(folder/"routed.isa").read_text()
    out={}
    for name,s in metadata((folder/"routed.notes").read_text()).items():
        if not name.startswith("route_") and name not in ("p16_pack_pairs","tile_pack_vec"):
            continue
        body=code.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        i8=body.count("v_wmma_i32_16x16x16_iu8")
        fp=body.count("v_wmma_f32_16x16x16_f16")
        if s["wavefront_size"]!=32 or (name.startswith("route_i8") and (not i8 or fp)) or (
                name.startswith("route_fp") and (not fp or i8)):
            raise ValueError(f"review ISA {name}")
        out[name]=dict(kernel=name,wmma_i8=i8,wmma_half=fp,wave=s["wavefront_size"],
                       vgpr=s["vgpr_count"],sgpr=s["sgpr_count"],lds=s["group_segment_fixed_size"],
                       spills=s["vgpr_spill_count"]+s["sgpr_spill_count"],private=s["private_segment_fixed_size"],
                       scratch_ops=body.count("scratch_load")+body.count("scratch_store"))
    if len(out)!=12:
        raise ValueError(f"missing specialization {list(out)}")
    write(folder/"routed-isa.csv",list(out.values()))
    print("spills",[k for k,v in out.items() if v["spills"] or v["scratch_ops"]],flush=True)
    return out


def get_weights(gguf,asset,name):
    fmt,shape,off=asset["tensors"][name]
    if shape!=[2048,512,256]:
        raise ValueError(f"wrong expert matrix {shape}")
    tp=gguf.GGMLQuantizationType[fmt]
    size,span=gguf.GGML_QUANT_SIZES[tp]
    raw=np.memmap(asset["path"],mode="r",dtype="u1",offset=asset["data_start"]+off,
                  shape=(256,512,2048//size*span))
    return fmt,raw,tp


def reference(gguf,raw,tp,desc,pairs,x):
    # Include both ends of the launch space, full tiles and the last active row.
    samples=np.unique(np.r_[np.linspace(0,len(desc)-1,16,dtype=int),np.argmax(desc[:,2])])
    take=[]
    got=[]
    for expert,start,count in desc[samples].astype(int):
        pos=start+np.unique(np.r_[0:min(16,count),count-1])
        inp=x[pairs[pos]>>8].astype("f8")
        gate,up=(inp@gguf.dequantize(w[expert,:64],tp).astype("f8").T for w in raw)
        result=gate*(up/16.)/(1+np.exp(-gate))
        take.append(pos)
        got.append(result)
    return np.concatenate(take),np.vstack(got)


def compare(gpu,info,gguf,root,assets,i,model,tensor,stream):
    layer=int(tensor.split(".")[1])
    path=root/"selected"/(model+"-numeric")/"base.routes"
    routes=np.fromfile(path,"u1").reshape(510,40,8)[:,layer,:].copy()
    desc,pairs,counts=descriptors(routes)
    n,t=len(pairs),len(routes)
    data=[get_weights(gguf,assets[model],name) for name in (tensor,tensor.replace("_gate_","_up_"))]
    if data[0][0]!=data[1][0]:
        raise ValueError("mismatched gate and up formats")
    fmt=data[0][0]
    code=FORMATS[fmt]
    raw=[v[1] for v in data]
    x=np.random.default_rng(138090+i).standard_normal((t,2048),dtype="f4")
    src=gpu.upload(x)
    work=gpu.buf(2*t*2048)
    dst=gpu.buf(2*n*512)
    g,u=[gpu.upload(w) for w in raw]
    d,p=map(gpu.upload,(desc,pairs))
    args=[g,u,work,dst,2048,512,n,t,d,p]
    jobs={}
    for mode,name,grid,block,dims in (("fp","p16_pack_pairs",(t,1),256,(2048,2048,t)),
                                     ("i8","tile_pack_vec",(8,(t+15)//16),512,(2048,t))):
        pack=gpu.kernel(name,grid,block,src,work,*dims)
        prod=gpu.kernel(f"route_{mode}_{code}",(8,len(desc)),128,*args)
        jobs[mode]=(pack,prod)
    gpu.elapsed([gpu.kernel("pack_dot",(8*t,1),256,src,work,2048)])
    packed=gpu.download(work,(t,64,36),np.uint8)
    _,exact,_,_=activation_sample(x,packed)
    gpu.elapsed([jobs["i8"][0]])
    verify_pack(gpu.download(work,(64,(t+15)//16,640),np.uint8),packed,False)
    idx,ref=reference(gguf,raw,data[0][2],desc,pairs,x)
    idx2,qref=reference(gguf,raw,data[0][2],desc,pairs,exact)
    assert np.array_equal(idx,idx2)
    meta=dict(id=i,model=model,layer=layer,fmt=fmt,k=2048,r=512,t=t,pairs=n,
              route_file_sha256=sha(path),route_sha256=hashlib.sha256(routes).hexdigest(),
              source_sha256=hashlib.sha256(x).hexdigest(),weights=[hashlib.sha256(w).hexdigest() for w in raw],
              experts=int((counts>0).sum()),max_tokens=int(counts.max()),descriptors=len(desc),
              fill_pct=100*n/(64*len(desc)),tiles_sha256=hashlib.sha256(desc).hexdigest(),
              pairs_sha256=hashlib.sha256(pairs).hexdigest(),checked_outputs=n*512,
              count_histogram=np.bincount(desc[:,2].astype(int),minlength=65).tolist())
    diagnostic={}
    for mode,chain in jobs.items():
        gpu.call("hipMemset",dst,255,N(2*n*512))
        gpu.elapsed(chain)
        gpu.check()
        y=gpu.download(dst,(8,n,64),np.float16)
        if not np.isfinite(y).all():
            raise ValueError(f"invalid or unwritten rows {model} {fmt} {mode}")
        result=y[0,idx,:]
        oracle=ref if mode=="fp" else qref
        diagnostic[mode]=dict(output_sha256=hashlib.sha256(y).hexdigest(),
                              vs_fp64=error(result,ref),vs_q8=error(result,qref),
                              vs_operand=error(result,oracle),checked=result.size)
    # The outputs must be fully written and match their reference orientation
    # before timing. Record rounding, including the final FP16 conversion.
    for order,first in enumerate(("fp","i8","i8","fp")):
        for mode in (first,"fp" if first=="i8" else "i8"):
            pack,job=jobs[mode]
            packtime=time_block(gpu,[pack])
            solo=time_block(gpu,[job])
            full=time_block(gpu,[pack,job])
            gpu.check()
            row=dict(meta,**diagnostic[mode],**info[job.name],mode=mode,pair=order+1,first=first,
                     blocks_per_cu=job.blocks_per_cu,pack=packtime,solo=solo,full=full)
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            yield row
    gpu.clear()


def summarize(rows):
    a,b=([r for r in rows if r["mode"]==m] for m in ("fp","i8"))
    if [x["pair"] for x in a]!=[1,2,3,4] or [x["pair"] for x in b]!=[1,2,3,4]:
        raise ValueError("incomplete pairs")
    s={k:v for k,v in a[0].items() if k in ("id","model","layer","fmt","k","r","t","pairs","experts",
       "max_tokens","descriptors","fill_pct","checked","checked_outputs","route_sha256","source_sha256")}
    for name in ("pack","solo","full"):
        for group in (a,b):
            key=group[0]["mode"]+"_"+name
            values=[x[name]["host_us"] for x in group]
            s[key+"_us"]=median(values)
            s[key+"_trials_us"]=json.dumps(values)
        ratios=[x[name]["host_us"]/y[name]["host_us"] for x,y in zip(a,b)]
        s[name+"_speedup"]=median(ratios)
        s[name+"_min"]=min(ratios)
        s[name+"_max"]=max(ratios)
    for row in (a[0],b[0]):
        prefix=row["mode"]+"_"
        for key in ("kernel","blocks_per_cu","output_sha256"):
            s[prefix+key]=row[key]
        for key in ("vs_fp64","vs_q8","vs_operand"):
            for item in ("max_abs","rel_l2","cosine"):
                s[prefix+key+"_"+item]=row[key][item]
    return s


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--gguf-py",type=Path)
    args=p.parse_args()
    folder=args.folder
    root=folder.parent
    info=assembly(folder)
    gguf=reader(args.gguf_py)
    assets=load(root/"unsloth"/"assets.json")
    projections=list(shapes(assets))
    results=[]
    gpu=RoutedDevice(folder/"routed.co")
    try:
        with (folder/"routed.jsonl").open("x",encoding="utf8") as stream:
            for i in (0,1,9,10,11):
                name,tensor=projections[i]
                trials=list(compare(gpu,info,gguf,root,assets,i,name,tensor,stream))
                row=summarize(trials)
                results.append(row)
                print(i,name,row["fmt"],row["full_speedup"],row["i8_vs_operand_rel_l2"],flush=True)
    finally:
        gpu.close()
    write(folder/"routed.csv",results)


if __name__=="__main__":
    main()
