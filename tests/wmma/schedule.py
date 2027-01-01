"""Development-only fused MoE replay. Compare identical inputs with all packing costs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

from bench import metadata, reader
from code_bench import activation_sample, time_block
from device import N
from panels import FORMATS, shapes
from replay import load, sha
from report import write
from routed import RoutedDevice, descriptors, get_weights
from tiles import verify_pack

UNSPLIT = ("ordered", "header", "ahead")
SPLIT = ("split", "staged", "convert", "integer")
COST_ONLY = ("convert", "integer")
MODES = ("fp", "lds", *UNSPLIT, *SPLIT)
DENOMINATORS = {"fp": "fp", "lds": "fp", "ordered": "lds", "header": "ordered",
                "ahead": "header", "split": "header", "staged": "split",
                "convert": "staged", "integer": "convert"}


def digest_bytes(x):
    return hashlib.sha256(x).hexdigest()


def inspect(folder):
    s = (folder/"schedule.isa").read_text()
    out = {}
    for name, data in metadata((folder/"schedule.notes").read_text()).items():
        if not name.startswith(("plan_", "route_")) and name not in (
                "order_panels", "tile_pack_vec", "p16_pack_pairs"):
            continue
        body = s.split("<"+name+">:", 1)[1].split("\n\n", 1)[0]
        i8 = body.count("v_wmma_i32_16x16x16_iu8")
        fp = body.count("v_wmma_f32_16x16x16_f16")
        if data["wavefront_size"] != 32 or (
                name.startswith(("plan_", "route_i8_")) and (not i8 or fp)) or (
                name.startswith("route_fp_") and (not fp or i8)):
            raise ValueError("review ISA "+name)
        out[name] = dict(kernel=name, i8=i8, fp=fp, wave=32, vgpr=data["vgpr_count"],
                         lds=data["group_segment_fixed_size"], sgpr=data["sgpr_count"],
                         spill=data["vgpr_spill_count"]+data["sgpr_spill_count"],
                         private=data["private_segment_fixed_size"],
                         scratch=body.count("scratch_load")+body.count("scratch_store"),
                         global_loads=body.count("global_load"), waits=body.count("s_wait_loadcnt"),
                         perm=body.count("v_perm_b32"), branches=body.count("s_cbranch"),
                         converts=body.count("v_cvt_f32_i32"), barrier=body.count("s_barrier"),
                         f32_math=len(re.findall(r"v_(?:dual_)?(?:mul|add|fma|fmac)_f32", body)))
    if len(out) != 88:
        raise ValueError(f"coverage {len(out)}")
    write(folder/"schedule-isa.csv", list(out.values()))
    print("ISA", len(out), "spill or scratch", [n for n,r in out.items() if r["spill"] or r["scratch"]])
    return out


def panel_layout(desc, pairs):
    # Allow gaps between descriptors. Duplicated final tokens only fill masked lanes.
    n = len(pairs)
    count = n//16 + len(desc)
    order = np.full((count, 16), -1, dtype="i4")
    end = 0
    for i, (_, first, length) in enumerate(desc.astype(int)):
        if first != end or not 1 <= length <= 64:
            raise ValueError("invalid descriptor")
        end = first + length
        for tile in range((length+15)//16):
            slot = first//16 + i + tile
            if slot >= count or (order[slot] >= 0).any():
                raise ValueError("overlapping panels")
            ix = np.minimum(first+16*tile+np.arange(16), end-1)
            order[slot] = pairs[ix] >> 8
    if n != end:
        raise ValueError("missing pairs")
    return order


def validate_panels(ordered, packed, slots):
    used = slots[:,0] >= 0
    if not (ordered[~used] == 0xa5).all():
        raise ValueError("gap touched")
    hi = slots[used].reshape(-1)
    actual = np.ascontiguousarray(ordered[used].transpose(1,0,2))
    verify_pack(actual, packed[hi], False)


def account(desc, pairs, k, rows, weight_bytes):
    # Count logical panel writes and uses, not cache lines, counters or PCIe transfers.
    n = len(pairs)
    slots = panel_layout(desc, pairs)
    used = int(np.count_nonzero(slots[:,0] >= 0))
    size = k//32*640
    waves = rows//16
    groups = n*rows*2*(k//32)
    return dict(descriptors=len(desc), experts=len(np.unique(desc[:,0])),
                pairs=n, stripes=used, slots=len(slots), slots_bytes=len(slots)*size,
                stripe_write_bytes=used*size, issued_token_rows=used*16,
                fill_pct=100*n/(16*used), lds_gather_rows=64*len(desc)*(rows//64),
                packed_rows=16*used, waves_per_stripe=waves,
                distinct_weight_bytes=weight_bytes*len(np.unique(desc[:,0])),
                descriptor_weight_bytes=weight_bytes*len(desc),
                group_contributions=groups, padded_contributions=used*16*rows*2*(k//32),
                wmma_wave_ops=used*waves*2*(k//16), superblocks=len(desc)*rows*2*(k//256))


def jobs(gpu, p, src, work, ordered, g, u, out, d, pairs, t, k, r, n, count):
    h = gpu.kernel("p16_pack_pairs", (t,1), 256, src,work,k,k,t)
    q = gpu.kernel("tile_pack_vec", (k//256,(t+15)//16), 512, src,work,k,t)
    order = gpu.kernel("order_panels", (k//128,count), 128, work,ordered,k,t,d,pairs)
    grid = (r//64, count)
    controls = (g,u,work,out,k,r,n,t,d,pairs)
    for mode, label, pack in (("fp","fp",h), ("lds","i8",q)):
        yield mode, [pack], [gpu.kernel(f"route_{label}_{p}", grid,128,*controls)]
    for mode in (*UNSPLIT, *SPLIT):
        prods = [gpu.kernel(f"plan_{mode}_{p}_{limit}",grid,128,g,u,ordered,out,k,r,n,d,
                            8*limit if limit>1 else 0)
                 for limit in ((0,) if mode in UNSPLIT else (1,2,4))]
        yield mode, [q,order], prods


def run_case(gpu, gguf, folder, assets, code, case, projection, reference, stream, meta):
    root = folder.parent
    model, tensor = projection
    layer = int(tensor.split(".")[1])
    route = root/"selected"/(model+"-numeric")/"base.routes"
    tokens = np.fromfile(route,"u1").reshape(510,40,8)[:,layer,:].copy()
    desc, pairs, counts = descriptors(tokens)
    slots = panel_layout(desc, pairs)
    t, n = len(tokens), len(pairs)
    k, r = 2048, 512
    data = [get_weights(gguf,assets[model],name) for name in (tensor,tensor.replace("_gate_","_up_"))]
    fmt = data[0][0]
    if data[1][0] != fmt:
        raise ValueError("mixed gate/up")
    p = FORMATS[fmt]
    x = np.random.default_rng(138090+case).standard_normal((t,k),dtype="f4")
    weights = [a[1] for a in data]
    hashes = dict(source_sha256=digest_bytes(x),route_sha256=digest_bytes(tokens),
                  weights=[digest_bytes(w) for w in weights], tiles_sha256=digest_bytes(desc),
                  pairs_sha256=digest_bytes(pairs), route_file_sha256=sha(route))
    if any(reference["i8"][name]!=value or reference["fp"][name]!=value
           for name,value in hashes.items()):
        raise ValueError("changed replay inputs")
    cost = account(desc,pairs,k,r,sum(w.nbytes for w in weights)//len(counts))
    params = dict(meta, **hashes, **cost, id=case, model=model, layer=layer, fmt=fmt,
                  k=k, r=r, t=t, histogram=np.bincount(desc[:,2].astype(int),minlength=65).tolist())
    g,u = map(gpu.upload, weights)
    d,ids = map(gpu.upload, (desc,pairs))
    src = gpu.upload(x)
    work = gpu.buf(2*t*k)
    ordered = gpu.buf(cost["slots_bytes"])
    dst = gpu.buf(2*n*r)
    plans = {m: (a,b) for m,a,b in jobs(gpu,p,src,work,ordered,g,u,dst,d,ids,t,k,r,n,len(desc))}
    gpu.elapsed([gpu.kernel("pack_dot", (t*k//256,1),256,src,work,k)])
    packed = gpu.download(work,(t,k//32,36),np.uint8)
    activation_sample(x,packed)
    gpu.elapsed(plans["ordered"][0])
    verify_pack(gpu.download(work,(k//32,(t+15)//16,640),np.uint8),packed,False)
    validate_panels(gpu.download(ordered,(len(slots),k//32,640),np.uint8),packed,slots)
    gpu.check()
    expect = {m: reference["fp" if m=="fp" else "i8"]["output_sha256"] for m in MODES}
    outcomes = {}
    for mode, (pack,prod) in plans.items():
        gpu.call("hipMemset", dst,255,N(2*n*r))
        gpu.elapsed(pack+prod)
        gpu.check()
        y = gpu.download(dst,(r//64,n,64),np.float16)
        if not np.isfinite(y).all():
            raise ValueError(f"invalid output {mode}")
        value = digest_bytes(y)
        if mode not in COST_ONLY and value != expect[mode]:
            raise ValueError(f"changed output {mode} {value} {expect[mode]}")
        if mode=="integer" and value!=outcomes["convert"]:
            raise ValueError("raw-code diagnostics disagree")
        outcomes[mode]=value
    print(model,layer,fmt,"verified",n*r,"values per mode",flush=True)
    for order, reverse in enumerate((False,True,True,False)):
        for mode in (reversed(MODES) if reverse else MODES):
            pack,prod = plans[mode]
            packtime = time_block(gpu,pack[:1])
            rearrange = time_block(gpu,pack[1:]) if len(pack)>1 else None
            solo = time_block(gpu,prod)
            full = time_block(gpu,pack+prod)
            gpu.check()
            row = dict(params, mode=mode, diagnostic=mode in COST_ONLY,
                       checked_outputs=n*r, output_sha256=outcomes[mode], pair=order+1,
                       reverse=reverse, kernels=[j.name for j in pack+prod],
                       blocks_per_cu=[j.blocks_per_cu for j in prod],
                       spills=[code[j.name]["spill"] for j in prod],
                       pack=packtime, reorder=rearrange, solo=solo, full=full)
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            yield row
    gpu.clear()


def summarize(rows):
    by = {m:[v for v in rows if v["mode"]==m] for m in MODES}
    if any([v["pair"] for v in b]!=[1,2,3,4] for b in by.values()):
        raise ValueError("missing or duplicated observation")
    for mode, group in by.items():
        head=group[0]
        row={k:v for k,v in head.items() if k not in ("weights","histogram","pair","reverse",
                                                          "pack","reorder","solo","full")}
        for k in ("kernels","blocks_per_cu","spills"):
            row[k]=" + ".join(map(str,head[k]))
        row["extra_bytes"]=0 if mode in ("fp","lds") else head["slots_bytes"]
        row["control"]=DENOMINATORS[mode]
        for phase in ("pack","reorder","solo","full"):
            if head[phase] is None:
                row[phase+"_us"]=None
                row[phase+"_trials_us"]=None
                continue
            v=[a[phase]["host_us"] for a in group]
            row[phase+"_us"]=median(v)
            row[phase+"_trials_us"]=json.dumps(v)
            if phase not in ("full","solo"):
                continue
            for label,key in (("control",row["control"]),("fp","fp"),("lds","lds"),("ahead","ahead")):
                b=[a[phase]["host_us"] for a in by[key]]
                speed=[i/j for i,j in zip(b,v)]
                prefix=phase+"_vs_"+label
                row[prefix]=median(speed)
                row[prefix+"_min"]=min(speed)
                row[prefix+"_max"]=max(speed)
                row[prefix+"_delta_us"]=median(j-i for i,j in zip(b,v))
        yield row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--gguf-py",type=Path)
    parser.add_argument("--isa-only",action="store_true")
    args=parser.parse_args()
    folder=args.folder
    code=inspect(folder)
    if args.isa_only:
        return
    gguf=reader(args.gguf_py)
    assets=load(folder.parent/"unsloth"/"assets.json")
    cases=list(shapes(assets))
    ref=folder.parent/"L0-routed3"/"routed.jsonl"
    baseline=[json.loads(v) for v in ref.read_text().splitlines()]
    gpu=RoutedDevice(folder/"schedule.co")
    try:
        if "9070 XT" not in gpu.name:
            raise ValueError("device mismatch")
        meta=dict(device=gpu.name,module=sha(folder/"schedule.co"),reference_sha256=sha(ref))
        result=[]
        with (folder/"schedule.jsonl").open("x",encoding="utf8") as stream:
            for case in (0,1,9,10,11):
                prior={r["mode"]:r for r in baseline if r["pair"]==1 and r["id"]==case}
                rows=list(run_case(gpu,gguf,folder,assets,code,case,cases[case],prior,stream,meta))
                result.extend(summarize(rows))
                print([(r["mode"],round(r["full_vs_fp"],3)) for r in result[-len(MODES):]],flush=True)
    finally:
        gpu.close()
    write(folder/"schedule.csv",result)


if __name__=="__main__":
    main()
