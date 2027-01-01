"""Isolated native-block experiments against the exact HIP objects of the trial build."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from device import Device, P, N
from bench import metadata
from stats import save

# Name, block size, bytes. Generate data in GGUF layout without model conversion.
formats = {
    "iq4": ("IQ4_XS",256,136), "q4": ("Q4_K",256,144), "q5": ("Q5_K",256,176),
    "q6": ("Q6_K",256,210), "q8": ("Q8_0",32,34), "iq3": ("IQ3_S",256,110),
    "iq2s": ("IQ2_S",256,82), "iq2xxs": ("IQ2_XXS",256,66), "iq2xs": ("IQ2_XS",256,74),
    "q2": ("Q2_K",256,84), "q3": ("Q3_K",256,110), "nl": ("IQ4_NL",32,18),
    "iq3xxs": ("IQ3_XXS",256,98), "iq1s": ("IQ1_S",256,50), "iq1m": ("IQ1_M",256,56),
    "q4_0": ("Q4_0",32,18), "q4_1": ("Q4_1",32,20), "q5_0": ("Q5_0",32,22), "q5_1": ("Q5_1",32,24),
    "q1_0": ("Q1_0",128,18), "q2_0": ("Q2_0",64,18), "tq1_0": ("TQ1_0",256,54), "tq2_0": ("TQ2_0",256,66),
    "q8k": ("Q8_K",256,292), "mxfp4": ("MXFP4",32,17), "nvfp4": ("NVFP4",64,36),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def blocks(tag, k, r, rng):
    enc, group, size = formats[tag]
    data = rng.integers(0,256,(r,k//group,size),dtype="u1")
    if tag=="mxfp4":
        data[:,:,0] = rng.integers(117,124,(r,k//group),dtype="u1")
    elif tag=="nvfp4":
        data[:,:,:4] = rng.integers(12,41,(r,k//group,4),dtype="u1")
    elif tag=="iq1m":
        # The high nibble of each of four scale words stores part of d.
        scales=data[:,:,48:].view("<u2")
        bits=rng.uniform(.0001,.0004,scales.shape[:-1]).astype("<f2").view("<u2")
        for j in range(4):
            scales[:,:,j]=(scales[:,:,j]&0xfff)|(((bits>>(4*j))&15)<<12)
    elif tag=="q8k":
        data[:,:,:4].view("<f4")[:] = .00043
        # Preserve sum metadata even though this dot does not read it.
        data[:,:,260:].view("<i2")[:] = data[:,:,4:260].view("i1").reshape(r,-1,16,16).sum(-1)
    else:
        start = dict(q6=208, q2=80, q3=108, tq1_0=52, tq2_0=64).get(tag,0)
        if tag=="tq2_0":
            # Code 3 is not a trit.
            codes=rng.integers(0,3,(*data.shape[:2],4,64),dtype="u1")
            data[:,:,:64]=sum(codes[:,:,j]<<(2*j) for j in range(4))
        length = 4 if tag in ("q4","q5","q2","q4_1","q5_1") else 2
        target = data[:,:,start:start+length].view("<f2")
        target[:] = rng.uniform(.6,1.2,target.shape) * (.00045 if group==32 else .000016)
    return data


def isa(image, out):
    asm = image.with_suffix(".isa").read_text()
    rows = []
    for name,m in metadata(image.with_suffix(".notes").read_text()).items():
        if not name.startswith(("dual_","gl1_","gl2_","mv4_","vr2_")):
            continue
        text = asm.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        rows.append(dict(kernel=name, wave=m["wavefront_size"], vgpr=m["vgpr_count"],
                         lds=m["group_segment_fixed_size"], private=m["private_segment_fixed_size"],
                         spill=m["vgpr_spill_count"]+m["sgpr_spill_count"],
                         scratch=text.count("scratch_"), wmma=text.count("v_wmma_f32_16x16x16_f16"),
                         dot4=text.count("dot4"), loads=text.count("global_load")))
    save(out/"isa.csv",rows)
    if not rows or any(r["wave"]!=32 or (r["kernel"].startswith("dual_") and not r["wmma"]) for r in rows):
        raise RuntimeError("unexpected ISA")


class Runner:
    def __init__(self, a):
        self.a = a
        a.out.mkdir(parents=True)
        paths = {s:a.base/(s+".hsaco") for s in ("kernels","quants")}
        paths["trial"] = a.build/"compact.hsaco"
        isa(paths["trial"],a.out)
        self.plan = dict(argv=sys.argv, start=time.time(), images={k:digest(p.read_bytes()) for k,p in paths.items()},
                         source=digest(Path(__file__).read_bytes()), weights={}, modules={})
        self.g = g = Device(paths["kernels"])
        self.mods = {"kernels":g.module}
        for key in ("quants","trial"):
            self.mods[key] = P()
            g.call("hipModuleLoad",ct.byref(self.mods[key]),os.fsencode(paths[key]))
        self.checks, self.times = [], []

    def kernel(self, name, *args):
        for key, module in self.mods.items():
            if not self.g.lib.hipModuleGetFunction(ct.byref(P()),module,name.encode()):
                self.plan["modules"][name]=key
                self.g.module=module
                return self.g.kernel(name,*args)
        raise ValueError("kernel unavailable "+name)

    def compare(self, label, paths, outputs, repeat):
        g = self.g
        accepted = []
        for variant,jobs in paths.items():
            for p,size,dtype in outputs:
                g.call("hipMemset",p,255,N(size*np.dtype(dtype).itemsize))
            for job in jobs:
                job()
            g.check()
            got = [g.download(p,size,dtype) for p,size,dtype in outputs]
            if variant=="base":
                ref = got
            changed = [int(np.count_nonzero(i.view("u1")!=j.view("u1"))) for i,j in zip(got,ref)]
            ok = all(np.isfinite(i).all() for i in got)
            diff = [float(np.max(np.abs(i.astype("f")-j.astype("f")))) for i,j in zip(got,ref)]
            self.checks.append(dict(**label, variant=variant, finite=ok, changed_bytes=changed, max_abs=diff,
                                    sha=[digest(i) for i in got], guards=True,
                                    occupancy=[j.blocks_per_cu for j in jobs],
                                    submitted="/".join(j.name for j in jobs)))
            if not ok or any(changed):
                if variant=="base":
                    raise ValueError(label)
                continue
            accepted.append(variant)
            g.elapsed(jobs)
        graphs = {}
        if self.a.capture:
            # Isolate the host launch bottleneck on very short waves. Timings
            # of graph replays are never pooled with per-launch timings.
            for v in accepted:
                graph, executable = P(), P()
                g.call("hipStreamBeginCapture",g.stream,1)
                for _ in range(repeat):
                    for op in paths[v]:
                        op()
                g.call("hipStreamEndCapture",g.stream,ct.byref(graph))
                g.call("hipGraphInstantiate",ct.byref(executable),graph,P(),P(),N(0))
                g.call("hipGraphDestroy",graph)
                graphs[v] = executable
                paths[v] = [lambda handle=executable: g.call("hipGraphLaunch",handle,g.stream)]
                g.elapsed(paths[v])
                g.check()
                for (ptr,n,typ),orig in zip(outputs,ref):
                    if digest(g.download(ptr,n,typ)) != digest(orig):
                        raise ValueError("captured kernel mismatch")
        for i in range(self.a.pairs):
            for v in (accepted if i%2==0 else reversed(accepted)):
                if self.a.capture:
                    timing = {k:u/repeat for k,u in g.elapsed(paths[v],4).items()}
                else:
                    timing=g.elapsed(paths[v],repeat)
                self.times.append(dict(**label, variant=v,pair=i+1, order="AB" if i%2==0 else "BA",
                                       repeat=repeat,captured=self.a.capture,**timing))
        for handle in graphs.values():
            g.call("hipGraphExecDestroy",handle)

    def wave(self, tag, k, r, gate, up, rng):
        g, op = self.g, self.kernel
        x = g.upload(rng.standard_normal((8,k),dtype="f")*.25)
        pack,y = g.buf(k//32*36*8),g.buf(r*8*4)
        prepare = op("pack_rows",(k//128,8),128,x,pack,k,k,0,P(),0,0)
        prepare()
        g.check()
        for role,t in [("pair",1),("mv",1),("verify",4),("verify",8)]:
            lab = dict(encoding=formats[tag][0],k=k,n=r,t=t,role=role)
            if role=="pair":
                base = op("pair_"+tag,(r,1),32,gate,up,pack,y,k)
                variants = ["gl1","gl2"]
            elif role=="mv":
                base = op("mmvq_"+tag,((r+3)//4,1),128,gate,pack,y,k,r,P(),0)
                variants = ["mv4"]
            else:
                base = op("window_"+tag,((r+3)//4,t//4),128,gate,pack,y,k,r,t)
                variants = ["vr2"]
            runs = {"base":[base]}
            for v in variants:
                runs[v]=[op(v+"_"+tag,((r+3)//4,max(1,t//4)),128,gate,up,pack,y,k,r)]
            self.compare(lab,runs,[(y,r*t,"f")],24)

    def dual(self,tag,k,r,gate,up,rng):
        g,op = self.g,self.kernel
        down = g.upload(blocks("q8",r,k,rng))
        top=max(self.a.tokens)
        x=g.upload(rng.standard_normal((top,k),dtype="f")*.25)
        pack,left,right,out,y=[g.buf(top*s) for s in (2*k,4*r,4*r,2*r,4*k)]
        for t in self.a.tokens:
            def independent(fmt,w,src,dst,rows,cols):
                threads, tile = 256,512
                if fmt in ("iq3","iq2s"):
                    name = "iqd_stream_"+("12" if fmt=="iq3" else "11")
                    if fmt=="iq3" and t<=384 and min(rows,cols)>=4096:
                        tile = next(i for i in (128,192,256,384) if t<=i)
                        name="iqd_c"+str(tile)+"_12"
                        threads=128 if tile<384 else 256
                elif fmt=="q8" and 0<t%512<=256:
                    name, tile, threads = "p16_q8_4",256,128
                elif t%512==0:
                    name="p16_"+fmt+"_full"
                else:
                    name="p16_any_7" if fmt=="iq4" else "p16_"+fmt
                return op(name,(rows//64,(t+tile-1)//tile),threads,w,src,dst,rows,cols,t,0)
            first=op("p16_pack",((k*t+2047)//2048,1),256,x,pack,k,k,t)
            glu=op("p16_glu_pack",((r*t+2047)//2048,1),256,left,right,out,r,t,0)
            last=independent("q8",down,out,y,k,r)
            runs={"base":[first,independent(tag,gate,pack,left,r,k),
                          independent(tag,up,pack,right,r,k),glu,last]}
            for width in (128,192,256,384,512):
                if width == 192 and not 128 < t <= 192:
                    continue
                if width < min(256,t) or width > max(256,t+127) and width!=512:
                    continue
                if self.a.final and width != (256 if t<=256 else 384 if t<=384 else 512):
                    continue
                runs[str(width)] = [first,op(f"dual_{tag}_{width}",(r//32,(t+width-1)//width),
                                             128 if width==192 else 256,gate,up,pack,out,r,k,t,0),last]
            lab = dict(encoding=formats[tag][0],k=k,n=r,t=t,role="glu_down")
            self.compare(lab,runs,[(out,r*t,"f2"),(y,k*t,"f")],max(1,512//t))

    def run(self):
        a,g=self.a,self.g
        try:
            if a.trit_check:
                payload=(np.arange(256,dtype="u1")[:,None]+37*np.arange(66,dtype="u1")[None,:])
                status=g.buf(256*64*4)
                g.call("hipMemset",status,255,N(256*64*4))
                job=self.kernel("packed_trit_check",(256,1),64,g.upload(payload),status)
                job()
                g.check()
                errors=g.download(status,256*64,"u4")
                self.plan["trits"]=dict(words=2*errors.size, mismatched=int(np.count_nonzero(errors)))
                save(a.out/"trits.csv",[self.plan["trits"]])
                if np.any(errors):
                    raise ValueError("packed trit code mismatch")
                g.clear()
            for tag in a.tags:
                rng=np.random.default_rng(137+a.k+a.n)
                w=[blocks(tag,a.k,a.n,rng) for _ in range(2)]
                self.plan["weights"][tag]=[digest(i) for i in w]
                getattr(self,a.mode)(tag,a.k,a.n,*map(g.upload,w),rng)
                g.clear()
                print(tag,len(self.times),len(self.checks),flush=True)
            self.plan["completed"]=True
        finally:
            self.plan["end"]=time.time()
            (a.out/"plan.json").write_text(json.dumps(self.plan, indent=2),encoding="utf8")
            for name,rows in [("times",self.times),("checks",self.checks)]:
                if rows:
                    save(a.out/(name+".csv"),rows)
            g.module=self.mods["kernels"]
            g.clear()
            for key in ("trial","quants"):
                g.call("hipModuleUnload",self.mods[key])
            g.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("base","build","out"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("mode",choices=["wave","dual"])
    parser.add_argument("k",type=int)
    parser.add_argument("n",type=int)
    parser.add_argument("tags",nargs="+",choices=formats)
    parser.add_argument("--final",action="store_true")
    parser.add_argument("--capture",action="store_true")
    parser.add_argument("--trit-check",action="store_true")
    parser.add_argument("--pairs",type=int,default=2)
    parser.add_argument("--tokens",type=int,nargs="+",default=[128,512,2048])
    args=parser.parse_args()
    if (args.k<=0 or args.k%256 or args.n<=0 or args.n%256 or args.n*args.k>=2**32
            or min(args.tokens)<128 or max(args.tokens)>8192 or args.pairs<0):
        parser.error("invalid dimensions")
    if args.mode=="dual" and (min(args.k,args.n)<4096 or not set(args.tags)<=set("iq3 iq2s iq4 q4 q5 q6 q8".split())):
        parser.error("unsupported dual shape")
    Runner(args).run()
