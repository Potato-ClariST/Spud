"""Isolated FP16 active-tile replay. Six paired rounds with one control per block.

Inputs are the established capture and independent gate/up reference cases.
Weights are preloaded. Each timed sequence packs FP16 once and runs all
resident and staged gate/up slabs in capture order, without down or transfer.
"""
import argparse
import csv
import ctypes as ct
import json
import math
import os
from pathlib import Path
from statistics import median, stdev
import threading

import numpy as np

from fair import (FP, FORMATS, N, P, compare, digest_bytes, load, matrices, metadata,
                  monitor, parse, reader, sha, signatures, time_block, write)
from routed import RoutedDevice


CODES = {"IQ4_XS": 7, "Q4_K": 4, "Q5_K": 5}
PACK = "p16_pack_pairs"
MODES = ("fp", "fast", "skip")
PTR = (8, "global_buffer")
U32 = (4, "by_value")
GATE_ABI = [PTR]*4 + [U32]*4 + [PTR]*2
PACK_ABI = [PTR]*2 + [U32]*3


def entries(root):
    """Deduplicate by capture. Old hashes are controls, not timing samples."""
    data = root/"intpref"
    seen = set()
    coverage = {fmt: {"capture": set(), "independent": set()} for fmt in CODES}
    cases = []
    for folder, split in (("allslabs", "capture"), ("v-hold", "independent")):
        with (data/folder/"batches.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                fmt = row["fmt"]
                if row["mode"] != "fp" or fmt not in CODES:
                    continue
                model = "iq3s" if fmt == "IQ4_XS" else "q4"
                t, layer = int(row["t"]), int(row["layer"])
                path = data/row["model"]/"capture"/f"prefill-{t}-{layer}.bin"
                if (row["model"] != f"{split}-{model}" or not path.is_file()
                        or not path.with_suffix(".txt").is_file() or path in seen
                        or row["original_sha256"] != row["output_sha256"]):
                    raise ValueError(f"review {split} reference {path}")
                seen.add(path)
                coverage[fmt][split].add(t)
                cases.append((path, model, split, layer, t, fmt, row))
    for fmt, groups in coverage.items():
        if (not {473,1435,3022,5129} <= groups["capture"]
                or not {2060,8192} <= groups["independent"]):
            raise ValueError(f"incomplete input coverage {fmt}: {groups}")
    return cases


def inspect_isa(path, names):
    notes = path.with_suffix(".notes")
    isa = path.with_suffix(".isa")
    text = notes.read_text(encoding="utf8")
    asm = isa.read_text(encoding="utf8")
    records, abi = metadata(text), signatures(text)
    hashes = dict(module=path.name, module_sha256=sha(path), notes_sha256=sha(notes), isa_sha256=sha(isa))
    rows = []
    for name in names:
        expected = PACK_ABI if name == PACK else GATE_ABI
        if name not in records or abi.get(name) != expected:
            raise ValueError(f"{name}: expected {expected}, got {abi.get(name)}")
        item = records[name]
        marker = "<"+name+">:"
        if asm.count(marker) != 1:
            raise ValueError("missing or ambiguous disassembly for " + name)
        body = asm.split(marker,1)[1].split("\n\n",1)[0]
        fp = body.count("v_wmma_f32_16x16x16_f16")
        i8 = body.count("v_wmma_i32_16x16x16_iu8")
        threads = 256 if name == PACK else 128
        if (item["wavefront_size"] != 32 or bool(fp) != (name != PACK) or i8
                or item.get("max_flat_workgroup_size",threads) < threads):
            raise ValueError(f"unexpected FP16 ISA or launch bounds for {name}")
        rows.append(dict(**hashes, name=name, wave=32, threads=threads, fp=fp, i8=i8,
                         arguments=len(expected), vgpr=item["vgpr_count"], sgpr=item["sgpr_count"],
                         lds=item["group_segment_fixed_size"], private=item["private_segment_fixed_size"],
                         vgpr_spill=item["vgpr_spill_count"], sgpr_spill=item["sgpr_spill_count"],
                         spill=item["vgpr_spill_count"]+item["sgpr_spill_count"],
                         scratch=body.count("scratch_load")+body.count("scratch_store"),
                         loads=body.count("global_load"), waits=body.count("s_wait_loadcnt")))
    return rows, {name: abi[name] for name in names}


def check_control(folder, records):
    # Keep the linked sources read-only. live_prefill.check_isa writes to them.
    with (folder/"modules.csv").open(encoding="utf-8-sig",newline="") as f:
        expected = {Path(row["Path"]).name:row["Hash"].lower() for row in csv.DictReader(f)}
    for file, field in (("kernels.hsaco","module_sha256"), ("kernels.notes","notes_sha256"),
                        ("kernels.isa","isa_sha256")):
        if expected.get(file) != records[0][field]:
            raise ValueError("linked control changed: " + file)


def launch(gpu, extra, name, grid, args):
    # Resolve the function in its owning code object and keep both loaded.
    original = gpu.module
    if name.startswith("extra_"):
        gpu.module = extra
    try:
        return gpu.kernel(name, grid, 128, *args)
    finally:
        gpu.module = original


def orders():
    for i in range(6):
        variants = ("fast", "skip") if (i//2)%2 == 0 else ("skip", "fast")
        seq = ("fp", *variants)
        yield seq if i%2 == 0 else seq[::-1]


def emit(stream, **values):
    print(json.dumps(values, allow_nan=False), file=stream, flush=True)


def run_case(gpu, extra, gguf, assets, case, trace, isa):
    path, model, split, layer, t, fmt, ref = case
    capture_sha = sha(path)
    if capture_sha != ref["capture_sha256"]:
        raise ValueError(f"changed capture {path}")
    x, groups, inv, header = parse(path)
    actual, raw, _ = matrices(gguf, assets["v35-"+model], layer, inv, header)
    code = CODES[fmt]
    if (actual != fmt or FORMATS[actual] != code or x.shape != (t,2048)
            or digest_bytes(x) != ref["act_sha256"] or int(ref["checked"]) != 8*t*512):
        raise ValueError(f"reference geometry mismatch {path}")
    groups = [(d,p,w) for d,p,w in groups if len(d)]
    nt = sum(len(d) for d,_,_ in groups)
    active = sum(int(((d[:,2]+15)//16).sum()) for d,_,_ in groups)
    if (not nt or nt != int(ref["descriptors"]) or sum(len(p) for _,p,_ in groups) != 8*t
            or len(groups) != int(ref["partials"])):
        raise ValueError(f"wrong routed rows for {path}")
    names = {"fp":FP[code], "fast":f"extra_fast_{code}", "skip":f"extra_skip_{code}"}
    src, half = gpu.upload(x), gpu.buf(t*4096)
    pack = gpu.kernel(PACK, (t,1), 256, src, half, 2048,2048,t)
    jobs = {mode:[pack] for mode in MODES}
    outputs = []
    for desc, pairs, slots in groups:
        gate, up = [gpu.upload(np.ascontiguousarray(w[inv[slots]])) for w in raw]
        d, p = gpu.upload(desc), gpu.upload(pairs)
        n = len(pairs)
        # Each slab gets its own 256-byte guards at both ends, including the
        # internal slab boundaries that one large contiguous buffer would miss.
        y = gpu.buf(n*1024)
        outputs.append((y,n))
        args = (gate,up,half,y,2048,512,n,t,d,p)
        for mode, name in names.items():
            jobs[mode].append(launch(gpu,extra,name,(8,len(desc)),args))
    info = dict(fmt=fmt, code=code, t=t, layer=layer, split=split, model=ref["model"],
                capture_sha256=capture_sha, act_sha256=ref["act_sha256"], table_sha256=sha(path.with_suffix(".txt")),
                fp_sha256=ref["original_sha256"], gpu=gpu.name, checked=8*t*512,
                slabs=len(groups), slab_pairs=[n for _,n in outputs], descriptors=nt, active_16=active,
                available_16=4*nt, skip_fraction=1-active/(4*nt), packs=1, packed_bytes=4096*t,
                pack_kernel=PACK, pack_module_sha256=isa[PACK]["module_sha256"],
                guard_each_side=256, allocations=len(gpu.buffers))

    def poison():
        gpu.call("hipMemset",half,255,N(4096*t))
        for y,n in outputs:
            gpu.call("hipMemset",y,255,N(n*1024))

    def readback():
        gpu.check()
        # Use uint16 to include signed-zero differences. Concatenating slab
        # storage preserves the exact layout hashed by batches.py.
        buf = np.empty(8*t*512, dtype=np.uint16)
        offset = 0
        for y,n in outputs:
            size = n*512
            buf[offset:offset+size] = gpu.download(y,(size,),np.uint16)
            offset += size
        if offset != buf.size or not np.isfinite(buf.view(np.float16)).all():
            raise ValueError(f"unwritten or non-finite FP16 output {path.name}")
        return buf

    hashes, changed = {}, {}
    for mode, seq in jobs.items():
        poison()
        gpu.elapsed(seq)
        values = readback()
        if mode == "fp":
            baseline = values
        hashes[mode] = digest_bytes(values)
        changed[mode] = int(np.count_nonzero(values != baseline))
        if (hashes[mode] != ref["original_sha256"]) or changed[mode]:
            emit(trace, **info, phase="validation", mode=mode, changed=changed[mode],
                 output_sha256=hashes[mode], status="bitwise mismatch")
            raise ValueError(f"{mode} FP16 bitwise mismatch {fmt} T={t} L={layer}")

    times = {mode:[] for mode in MODES}
    for i, seq in enumerate(orders()):
        for position, mode in enumerate(seq):
            poison()
            timing = time_block(gpu,jobs[mode])
            # All validation and readback are outside the timed sequence.
            values = readback()
            mismatches = int(np.count_nonzero(values != baseline))
            ok = not mismatches and 0 < timing["host_us"] < math.inf
            emit(trace, **info, mode=mode, round=i+1, position=position, order="AB" if i%2==0 else "BA",
                 calls=[j.name for j in jobs[mode]], kernel=names[mode],
                 module_sha256=isa[names[mode]]["module_sha256"], timing=timing,
                 output_sha256=hashes[mode] if not mismatches else digest_bytes(values),
                 changed=mismatches, guard_ok=True, status="recorded" if ok else "invalid")
            if not ok:
                raise ValueError(f"invalid timing or output drift {mode} {path.name}")
            times[mode].append(timing["host_us"])
    rows = []
    for mode, v in times.items():
        control = times["fp"]
        ratios = [a/b for a,b in zip(control,v,strict=True)]
        deltas = [b-a for a,b in zip(control,v,strict=True)]
        speed, lo, hi, sd = compare(v,control)
        kernel = names[mode]
        meta = isa[kernel]
        row = dict(info, mode=mode, kernel=kernel, stage="complete", rounds=len(v), launches=len(jobs[mode]),
                   module_sha256=meta["module_sha256"], vgpr=meta["vgpr"], sgpr=meta["sgpr"],
                   lds=meta["lds"], spill=meta["spill"], scratch=meta["scratch"], private=meta["private"],
                   blocks_per_cu=jobs[mode][-1].blocks_per_cu, guard_ok=True, bitwise=True, changed=changed[mode],
                   output_sha256=hashes[mode], us=median(v), min_us=min(v), max_us=max(v), sd_us=stdev(v),
                   trials_us=json.dumps(v), vs_fp=speed, vs_fp_min=lo, vs_fp_max=hi, vs_fp_sd=sd,
                   vs_fp_trials=json.dumps(ratios), AB_vs_fp=median(ratios[::2]), BA_vs_fp=median(ratios[1::2]),
                   delta_us_vs_fp=median(deltas), paired_delta_us=json.dumps(deltas))
        row["slab_pairs"] = json.dumps(info["slab_pairs"])
        rows.append(row)
    gpu.clear()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--module",required=True,type=Path)
    p.add_argument("--name",default="extra-ops")
    p.add_argument("--gguf-py",required=True,type=Path)
    a = p.parse_args()
    if not a.name or a.name in (".","..") or Path(a.name).name != a.name:
        p.error("use a new directory name below iqfix")
    root = a.root.resolve()
    linked = root/"iqfix"/"linked"
    base = linked/"kernels.hsaco"
    module = a.module.resolve()
    out = root/"iqfix"/a.name
    plan = entries(root)
    base_rows, _ = inspect_isa(base,[PACK,*[FP[q] for q in CODES.values()]])
    check_control(linked,base_rows)
    new_rows, abi = inspect_isa(module,[f"extra_{m}_{q}" for q in CODES.values() for m in MODES[1:]])
    isa = {r["name"]:r for r in base_rows+new_rows}
    gguf = reader(a.gguf_py)
    assets = load(root/"unsloth"/"assets.json")
    telemetry = Path(load(root/"v35.json")["telemetry"])
    out.mkdir()
    write(out/"isa.csv",list(isa.values()))
    print(len(plan),"layer/length cases, six paired blocks, FP16 including pack",flush=True)
    gpu = RoutedDevice(base)
    extra = P()
    results = []
    event = threading.Event()
    mon = threading.Thread(target=monitor,args=(event,telemetry,out),daemon=True)
    mon.start()
    try:
        gpu.call("hipModuleLoad",ct.byref(extra),os.fsencode(module))
        gpu.abi.update(abi)
        with (out/"runs.jsonl").open("x",encoding="utf8") as trace:
            for case in plan:
                try:
                    rows = run_case(gpu,extra,gguf,assets,case,trace,isa)
                except Exception as err:
                    emit(trace, phase="failed", capture=case[0].name, fmt=case[5], error=str(err))
                    raise
                results.extend(rows)
                print(case[2],case[0].stem,case[5],[(r["mode"],round(r["vs_fp"],4)) for r in rows],flush=True)
    finally:
        event.set()
        mon.join(5)
        if results:
            write(out/"extra.csv",results)
        try:
            if extra.value:
                gpu.call("hipModuleUnload",extra)
        finally:
            gpu.close()


if __name__ == "__main__":
    main()
