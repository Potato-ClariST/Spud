"""IQ3_S projection screen with fixed GGUF blocks and repeated Q8_1 operands."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import re
from statistics import median
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bench import metadata
from device import Device,N,P
from replay import load,save,sha
from report import write
from routed import signatures


def reference(w,x):
    # 8 groups, 8 codebook indices per group. Accumulate 32 lanes with
    # FP64 products for single-round FP32 FMAs, then use the GPU XOR tree.
    text=Path("third_party/llama.cpp/ggml/src/ggml-common.h").read_text(encoding="utf8")
    raw=text.split(", iq3s_grid, 512)",1)[1].split("GGML_TABLE_END",1)[0]
    grid=np.array([int(t,0) for t in re.findall(r"0x[0-9a-fA-F]+|\d+",raw)],"<u4").view("u1").reshape(512,4)
    q=x[:,4:].view("i1").astype("<i4")
    dx=x[:,:2].copy().view("<f2").astype("<f4").ravel()
    idx=w[:,:,2:66].reshape(len(w),-1,8).astype("<i4")
    high=w[:,:,66:74].reshape(len(w),-1,1)
    idx |= ((high>>np.arange(8))&1).astype("<i4")<<8
    sign=np.unpackbits(w[:,:,74:106],axis=-1,bitorder="little").reshape(len(w),-1,32)
    weights=grid[idx].reshape(sign.shape).astype("<i4")*(1-2*sign.astype("<i4"))
    dots=(weights*q).sum(axis=-1)
    scale=np.repeat(w[:,:,106:].reshape(len(w),-1),2,axis=1)
    dots*=1+2*((scale>>(4*(np.arange(len(dx))%2)))&15)
    d=np.repeat(w[:,:,:2].copy().view("<f2").reshape(len(w),-1),8,axis=1).astype("<f4")
    a=np.zeros((len(w),32),"<f4")
    for j in range(0,len(dx),32):
        a[:]=a+dots[:,j:j+32]*(d*dx)[:,j:j+32]
    for delta in (16,8,4,2,1):
        a[:,:delta]+=a[:,delta:2*delta]
    return a[:,0]


def main(root,base,folder,trial,out):
    out.mkdir(parents=True)
    k,n=4096,6656
    asset=load(root/"assets.json")["muse"]
    model=Path(asset["path"])
    if (model.stat().st_size,model.stat().st_mtime_ns)!=(asset["size"],asset["modified_ns"]):
        raise ValueError("model changed")
    a,b=base/folder/"kernels.hsaco",base/trial/"stream.hsaco"
    notes=b.with_suffix(".notes").read_text()
    fields=metadata(notes)
    abi=signatures(notes)
    modes={key:256 if key.endswith("_wide") else 128 for key in fields if key.startswith("sp_iq3s_out_")}
    if not modes:
        raise ValueError("no kernels")
    for name in modes:
        m=fields[name]
        if (abi[name]!=[(8,"global_buffer")]*3+[(4,"by_value")]*2 or m["wavefront_size"]!=32
                or m["vgpr_spill_count"] or m["sgpr_spill_count"]):
            raise ValueError(name)
    plan=dict(argv=sys.argv,images=[sha(a),sha(b)],start=time.time(),tensors={},
              modes={name:fields[name] for name in modes})
    gpu=Device(a)
    original=gpu.module
    trial_module=P()
    gpu.call("hipModuleLoad",ct.byref(trial_module),os.fsencode(b))
    checks,times=[],[]
    jobs={key:[] for key in ["baseline",*modes]}
    try:
        for layer in range(0,48,4):
            key=f"blk.{layer}.attn_output.weight"
            fmt,dims,offset=asset["tensors"][key]
            if fmt!="IQ3_S" or dims!=[k,n,1,1]:
                raise ValueError(key)
            mat=np.memmap(model,"u1","r",offset=asset["data_start"]+offset,shape=(n,k//256,110))
            plan["tensors"][key]=hashlib.sha256(mat).hexdigest()
            w=gpu.upload(mat)
            if any("_plane" in name for name in modes):
                # Transpose only the five byte fields. Count zero transform
                # cost here to bound the possible gain before integration.
                fields_order=[(2,66),(74,106),(66,74),(106,110),(0,2)]
                plane=np.concatenate([mat[:,:,i:j].reshape(n,-1) for i,j in fields_order],axis=1)
                if plane.nbytes!=mat.nbytes or sorted(x for i,j in fields_order for x in range(i,j))!=list(range(110)):
                    raise ValueError("not a permutation")
                packed=gpu.upload(plane)
                plan["cost"]="decode only, excludes offline plane transpose"
            x,y,src=gpu.buf(k//32*36),gpu.buf(n*4),gpu.buf(k*4)
            gpu.module=original
            pack=gpu.kernel("pack_rows",(k//128,1),128,src,x,k,k,0,P(),65,0)
            jobs["baseline"].append(gpu.kernel("sp_iq3s_direct",(n//4,1),128,w,x,y,k,n,P(),0))
            gpu.module=trial_module
            for name,t in modes.items():
                jobs[name].append(gpu.kernel(name,(n//(t//32),1),t,packed if "_plane" in name else w,x,y,k,n))
            rng=np.random.default_rng(813+layer)
            for i,data in enumerate((np.zeros(k,"f"),np.resize(np.array([127,-127,.5,-.5,0],"f"),k),
                                     rng.standard_normal(k,dtype="f")*.25)):
                gpu.call("hipMemcpy",src,P(data.ctypes.data),N(data.nbytes),1)
                pack()
                gpu.check()
                pick=np.linspace(0,n-1,64,dtype=int)
                cpu=reference(mat[pick],gpu.download(x,(k//32,36),"u1"))
                for name,arr in jobs.items():
                    gpu.call("hipMemset",y,255,N(n*4))
                    arr[-1]()
                    gpu.check()
                    result=gpu.download(y,n)
                    if name=="baseline":
                        ref=result.copy()
                    diff=int((result.view("<u4")!=ref.view("<u4")).sum())
                    cpu_diff=int((result[pick].view("<u4")!=cpu.view("<u4")).sum())
                    checks.append(dict(layer=layer,mode=name,input=i,outputs=n,changed=diff,
                                       cpu_checked=len(pick),cpu_changed=cpu_diff,blocks_per_cu=arr[-1].blocks_per_cu))
                    if diff or cpu_diff or not np.isfinite(result).all():
                        raise ValueError(checks[-1])
        for actions in jobs.values():
            gpu.elapsed(actions,4)
        for i in range(6):
            for name in (list(modes) if i%2==0 else list(modes)[::-1]):
                pair=["baseline",name]
                for arm in (pair if i%2==0 else pair[::-1]):
                    t=gpu.elapsed(jobs[arm],32)
                    times.append(dict(pair=i+1,candidate=name,arm=arm,
                        host_us=t["host_us"]/len(jobs[arm]),gpu_us=t["event_us"]/len(jobs[arm])))
        for name in modes:
            print(name,*[round(median(t["host_us"] for t in times if t["candidate"]==name and t["arm"]==arm),3)
                         for arm in ("baseline",name)])
        plan["ok"]=True
    finally:
        gpu.module=original
        gpu.call("hipModuleUnload",trial_module)
        gpu.close()
        save(out/"plan.json",dict(plan,end=time.time()))
        if checks:
            write(out/"checks.csv",checks)
        if times:
            write(out/"times.csv",times)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
