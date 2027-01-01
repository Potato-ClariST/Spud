"""L0 FP16 down projection on captured MoE routes. No inference or profile edits.

All slabs are preloaded in their recorded order. Each input is packed once
and the linked original gate/up kernels produce the FP16 SwiGLU operand.
Only down launches are timed. First use, warm-ups and six paired blocks
are reported separately; first use is not a cold engine or cold-cache run.
"""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median, stdev
import threading
import time

import numpy as np

from fair import (FP, FORMATS, N, P, compare, digest_bytes, load, matrices, metadata,
                  monitor, parse, reader, sha, signatures, time_block, write)
from routed import RoutedDevice


PACK = "p16_pack_pairs"
MODES = ("fp", "skip", "fast")
DOWN = {4: "p16_down_q4", 5: "p16_down_q5", 6: "p16_down_q6",
        7: "p16_down_iq4", 12: "p16_down_any_12"}
# Select one layer per down format per T, independently of timings.
# The older v-hold Q4 gate/up example from L23 has Q6_K down, not Q5_K.
LAYERS = {
    "iq3s": {"IQ3_S": (0, 7), "IQ4_XS": (10, 39), "Q4_K": (16, 31)},
    "q4": {"Q5_K": (0, 15), "Q6_K": (24, 39)},
}
INPUTS = (("capture", "allslabs", (473, 1435, 3022, 5129)),
          ("independent", "v-hold", (2060, 8192)))
PTR, U32 = (8, "global_buffer"), (4, "by_value")
PACK_ABI = [PTR]*2 + [U32]*3
GATE_ABI = [PTR]*4 + [U32]*4 + [PTR]*2
DOWN_ABI = [PTR]*3 + [U32]*3 + [PTR]*2


def emit(stream, **fields):
    print(json.dumps(fields, allow_nan=False), file=stream, flush=True)


def orders():
    # All permutations, with each three-way sequence followed by its reverse.
    for i in range(3):
        order = MODES[i:] + MODES[:i]
        yield order
        yield order[::-1]


def entries(root, assets):
    lab = root/"intpref"
    plan = []
    for idx, (split, old, lengths) in enumerate(INPUTS):
        with (lab/old/"batches.csv").open(encoding="utf-8-sig", newline="") as src:
            previous = {(r["model"], int(r["t"]), int(r["layer"])): r
                        for r in csv.DictReader(src) if r["mode"] == "fp"}
        for t in lengths:
            for model, formats in LAYERS.items():
                key, folder = "v35-"+model, split+"-"+model
                tensors = assets[key]["tensors"]
                for fmt, layers in formats.items():
                    layer = layers[idx]
                    file = lab/folder/"capture"/f"prefill-{t}-{layer}.bin"
                    if not file.is_file() or not file.with_suffix(".txt").is_file():
                        raise FileNotFoundError(file)
                    g, u, down = [tensors[f"blk.{layer}.ffn_{part}_exps.weight"]
                                  for part in ("gate", "up", "down")]
                    if (g[:2] != u[:2] or g[1] != [2048, 512, 256] or FORMATS[g[0]] not in FP
                            or down[:2] != [fmt, [512, 2048, 256]] or FORMATS[fmt] not in DOWN):
                        raise ValueError(f"unexpected expert format {key} layer {layer}")
                    ref = previous.get((folder, t, layer))
                    if ref is None:
                        if not (model == "q4" and split == "independent" and fmt == "Q5_K"):
                            raise ValueError(f"missing original SwiGLU hash {file}")
                    elif (ref["fmt"] != g[0] or int(ref["checked"]) != 8*t*512
                          or ref["original_sha256"] != ref["output_sha256"]):
                        raise ValueError(f"wrong historical control {file}")
                    plan.append((file, key, split, layer, t, fmt, ref))
    coverage = {(FORMATS[c[5]], c[4]) for c in plan}
    if len(coverage) != len(plan) or any(len({t for q, t in coverage if q == code}) < 6 for code in DOWN):
        raise ValueError("incomplete or duplicated down coverage")
    return plan


def down_weights(gguf, asset, layer, fmt):
    actual, dims, off = asset["tensors"][f"blk.{layer}.ffn_down_exps.weight"]
    if actual != fmt or dims != [512, 2048, 256]:
        raise ValueError(f"unexpected down matrix {actual} {dims}")
    block, span = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[actual]]
    start = asset["data_start"] + off
    if block != 256 or span <= 0 or start < 0 or start + 256*2048*2*span > asset["size"]:
        raise ValueError("wrong GGUF block or offset")
    return np.memmap(asset["path"], mode="r", dtype="u1", offset=start,
                     shape=(256, 2048, 512//block*span))


def module_info(path, names, expected=None):
    files = [path, path.with_suffix(".notes"), path.with_suffix(".isa")]
    hashes = [sha(f) for f in files]
    if expected is not None:
        for f, digest in zip(files, hashes, strict=True):
            if expected.get(f.name) != digest:
                raise ValueError("changed linked control "+f.name)
    notes, asm = (f.read_text(encoding="utf8") for f in files[1:])
    records, abi = metadata(notes), signatures(notes)
    rows = []
    for name in names:
        sig = PACK_ABI if name == PACK else GATE_ABI if name in FP.values() else DOWN_ABI
        if name not in records or abi.get(name) != sig:
            raise ValueError(f"wrong ABI {name}: {abi.get(name)}")
        r = records[name]
        marker = "<"+name+">:"
        index = asm.find(marker)
        if index < 0 or asm.find(marker, index+1) >= 0:
            raise ValueError("missing or ambiguous ISA for "+name)
        end = asm.find("\n\n", index)
        body = asm[index:end if end >= 0 else len(asm)]
        fp = body.count("v_wmma_f32_16x16x16_f16")
        i8 = body.count("v_wmma_i32_16x16x16_iu8")
        threads = 256 if name == PACK else 128
        if (r["wavefront_size"] != 32 or (name != PACK) != bool(fp) or i8
                or r.get("max_flat_workgroup_size", threads) < threads):
            raise ValueError("unexpected FP16 code generation "+name)
        # Spills in an existing kernel remain visible in the result.
        rows.append(dict(name=name, module=path.name, module_sha256=hashes[0],
                         notes_sha256=hashes[1], isa_sha256=hashes[2],
                         arguments=len(sig), threads=threads, wave=32, fp=fp, i8=i8,
                         vgpr=r["vgpr_count"], sgpr=r["sgpr_count"], lds=r["group_segment_fixed_size"],
                         private=r["private_segment_fixed_size"], vgpr_spill=r["vgpr_spill_count"],
                         sgpr_spill=r["sgpr_spill_count"], spill=r["sgpr_spill_count"]+r["vgpr_spill_count"],
                         loads=body.count("global_load"), waits=body.count("s_wait_loadcnt"),
                         scratch=body.count("scratch_load")+body.count("scratch_store")))
    return rows, {name: abi[name] for name in names}


def inspect(linked, module):
    with (linked/"modules.csv").open(encoding="utf-8-sig", newline="") as src:
        expected = {Path(r["Path"]).name: r["Hash"].lower() for r in csv.DictReader(src)}
    names = ((linked/"kernels.hsaco", [PACK, FP[4], FP[5], FP[7], *(DOWN[q] for q in (4, 5, 6, 7))]),
             (linked/"quants.hsaco", [FP[10], FP[12], DOWN[12]]),
             (module, [f"extra_down_{mode}_{q}" for q in DOWN for mode in MODES[1:]]))
    isa, modules = {}, []
    for path, symbols in names:
        rows, abi = module_info(path, symbols, None if path == module else expected)
        isa.update({item["name"]: item for item in rows})
        modules.append((path, abi))
    return isa, modules


def load_modules(gpu, modules):
    handles = {}
    for i, (path, abi) in enumerate(modules):
        handle = gpu.module
        if i:
            handle = P()
            gpu.call("hipModuleLoad", ct.byref(handle), os.fsencode(path))
            gpu.extra.append(handle)
        gpu.abi.update(abi)
        handles.update(dict.fromkeys(abi, handle))

    def kernel(name, grid, *args):
        original = gpu.module
        gpu.module = handles[name]
        try:
            return gpu.kernel(name, grid, 256 if name == PACK else 128, *args)
        finally:
            gpu.module = original
    return kernel


def poison(gpu, buffers):
    for ptr, size in buffers:
        gpu.call("hipMemset", ptr, 255, N(size))


def finite(values, stage):
    # 0xffff is a NaN, so this rejects unwritten FP16 elements as well.
    bad = (values & 0x7c00) == 0x7c00
    if bad.any():
        raise ValueError(f"{stage}: {int(bad.sum())} nonfinite or unwritten half values")


def read_data(gpu, buffers, stage, reference=None):
    # Retain the control slab by slab. Compare raw bits, including signed zeros.
    gpu.check()
    digest = hashlib.sha256()
    saved = []
    for i, (ptr, size) in enumerate(buffers):
        data = gpu.download(ptr, (size//2,), np.uint16)
        if reference is None:
            finite(data, stage)
            digest.update(data)
            saved.append(data)
        elif not np.array_equal(reference[i], data):
            finite(data, stage)
            changed = int(np.count_nonzero(reference[i] != data))
            raise ValueError(f"{stage}: slab {i} has {changed} changed FP16 elements")
    return digest.hexdigest(), saved


def prepare(gpu, kernel, gguf, assets, case):
    path, key, split, layer, t, fmt, ref = case
    code = FORMATS[fmt]
    asset = assets[key]
    capture = sha(path)
    x, groups, inv, header = parse(path)
    gate_fmt, raw, _ = matrices(gguf, asset, layer, inv, header)
    raw_down = down_weights(gguf, asset, layer, fmt)
    gate_name = FP[FORMATS[gate_fmt]]
    groups = [(d, p, w) for d, p, w in groups if len(d)]
    nt = sum(len(d) for d, _, _ in groups)
    active = sum(int(((d[:, 2]+15)//16).sum()) for d, _, _ in groups)
    counts = [len(p) for _, p, _ in groups]
    input_sha = digest_bytes(x)
    if x.shape != (t, 2048) or sum(counts) != 8*t or not nt or not header.size:
        raise ValueError("unexpected activation or slab geometry")
    if ref and (capture != ref["capture_sha256"] or input_sha != ref["act_sha256"]
                or nt != int(ref["descriptors"]) or counts != json.loads(ref["slab_pairs"])):
        raise ValueError("changed capture or original route table")

    src, half = gpu.upload(x), gpu.buf(t*4096)
    before = [kernel(PACK, (t, 1), src, half, 2048, 2048, t)]
    names = {"fp": DOWN[code], **{m: f"extra_down_{m}_{code}" for m in MODES[1:]}}
    jobs = {m: [] for m in MODES}
    mids, outputs = [], []
    used = set()
    weight_hash = hashlib.sha256()
    for d, pairs, w in groups:
        ids = inv[w]
        if len(ids) != len(set(ids)) or used.intersection(ids):
            raise ValueError("duplicate physical expert slot")
        used.update(ids)
        gate, up = [gpu.upload(np.ascontiguousarray(r[ids])) for r in raw]
        weights = np.ascontiguousarray(raw_down[ids])
        weight_hash.update(weights)
        dw = gpu.upload(weights)
        desc, tokens = gpu.upload(d), gpu.upload(pairs)
        n = len(pairs)
        # Separate allocations preserve the guard regions between adjacent slabs.
        mid, output = gpu.buf(n*1024), gpu.buf(n*4096)
        mids.append((mid, n*1024))
        outputs.append((output, n*4096))
        before.append(kernel(gate_name, (8, len(d)), gate, up, half, mid, 2048, 512, n, t, desc, tokens))
        for mode, name in names.items():
            # Down consumes the slab-local, pair-ordered SwiGLU operand.
            # The final argument is a null pointer, not a 32-bit integer.
            jobs[mode].append(kernel(name, (16, len(d)), dw, mid, output, 512, 2048, n, desc, P()))

    def original():
        poison(gpu, [(half, t*4096), *mids])
        gpu.elapsed(before)
        finite(gpu.download(half, (t*2048,), np.uint16), PACK)
        return read_data(gpu, mids, "SwiGLU")[0]

    swiglu = original()
    expected = ref["original_sha256"] if ref else original()
    if swiglu != expected:
        raise ValueError("original FP16 SwiGLU mismatch")
    info = dict(model=key, split=split, t=t, layer=layer, fmt=fmt, code=code,
                gate_fmt=gate_fmt, gate_kernel=gate_name, pack_kernel=PACK,
                capture_sha256=capture, table_sha256=sha(path.with_suffix(".txt")),
                act_sha256=input_sha, swiglu_sha256=swiglu,
                swiglu_reference="historical" if ref else "same_binary_repeat",
                gguf_recorded_sha256=asset["sha256"], down_loaded_sha256=weight_hash.hexdigest(),
                down_loaded_bytes=len(used)*raw_down[0].nbytes, down_experts=len(used),
                gpu=gpu.name, allocations=len(gpu.buffers), guard_each_side=256,
                checked=8*t*2048, swiglu_checked=8*t*512, slabs=len(groups), slab_pairs=json.dumps(counts),
                descriptors=nt, active_16=active, available_16=4*nt, skip_fraction=1-active/(4*nt),
                stage="down_only", preloaded=True, cache_flush=False)
    return jobs, outputs, mids, info


def run_case(gpu, kernel, gguf, assets, case, trace, isa):
    jobs, outputs, mids, info = prepare(gpu, kernel, gguf, assets, case)
    info["gate_module_sha256"] = isa[info["gate_kernel"]]["module_sha256"]
    info["pack_module_sha256"] = isa[PACK]["module_sha256"]
    reference = None
    initial = {}
    for mode, seq in jobs.items():
        poison(gpu, outputs)
        start = time.time()
        initial[mode] = gpu.elapsed(seq)
        end = time.time()
        digest, saved = read_data(gpu, outputs, mode, reference)
        if mode == "fp":
            reference = saved
            info["fp_sha256"] = digest
        emit(trace, **info, mode=mode, kernel=seq[0].name, phase="first_use_validation",
             start_unix=start, end_unix=end, module_sha256=isa[seq[0].name]["module_sha256"],
             output_sha256=info["fp_sha256"], bitwise=True, guard_ok=True, timing=initial[mode])
    results = {m: [] for m in MODES}
    for i, sequence in enumerate(orders(), 1):
        for position, mode in enumerate(sequence):
            seq = jobs[mode]
            name = seq[0].name
            poison(gpu, outputs)
            start = time.time()
            timing = time_block(gpu, seq)
            end = time.time()
            read_data(gpu, outputs, mode, reference)
            # AB = original before this candidate. The middle arm changes order too.
            original_first = i % 2 == 1 if mode == "fp" else position > sequence.index("fp")
            pair = "AB" if original_first else "BA"
            ok = all(0 < item["host_us"] < math.inf for item in (timing["warm"], *timing["times"]))
            emit(trace, **info, mode=mode, phase="paired", round=i, position=position, order=pair,
                 sequence=sequence, kernel=name, calls=[op.name for op in seq],
                 module_sha256=isa[name]["module_sha256"], timing=timing,
                 start_unix=start, end_unix=end, bitwise=True, changed=0, guard_ok=True,
                 output_sha256=info["fp_sha256"], status="recorded" if ok else "invalid")
            if not ok:
                raise ValueError(f"invalid timing {mode}")
            results[mode].append((pair, timing))
    if read_data(gpu, mids, "SwiGLU after down")[0] != info["swiglu_sha256"]:
        raise ValueError("down modified input")
    control = [entry["host_us"] for _, entry in results["fp"]]
    rows = []
    for mode, measured in results.items():
        name = jobs[mode][0].name
        meta = isa[name]
        v = [entry["host_us"] for _, entry in measured]
        warm = [entry["warm"]["host_us"] for _, entry in measured]
        ratios = [a/b for a, b in zip(control, v, strict=True)]
        deltas = [b-a for a, b in zip(control, v, strict=True)]
        speed, lo, hi, sd = compare(v, control)
        direction = {label: [r for r, (o, _) in zip(ratios, measured, strict=True) if o == label]
                     for label in ("AB", "BA")}
        if any(len(values) != 3 for values in direction.values()):
            raise ValueError("unbalanced paired orders")
        rows.append(dict(info, mode=mode, kernel=name, rounds=len(v), launches=len(jobs[mode]),
                         module_sha256=meta["module_sha256"], vgpr=meta["vgpr"], sgpr=meta["sgpr"],
                         lds=meta["lds"], spill=meta["spill"], scratch=meta["scratch"], private=meta["private"],
                         blocks_per_cu=jobs[mode][0].blocks_per_cu, guard_ok=True, bitwise=True, changed=0,
                         nonfinite=0, output_sha256=info["fp_sha256"], first_use_us=initial[mode]["host_us"],
                         warm_us=median(warm), warm_min_us=min(warm), warm_max_us=max(warm),
                         us=median(v), min_us=min(v), max_us=max(v), sd_us=stdev(v), trials_us=json.dumps(v),
                         vs_fp=speed, vs_fp_min=lo, vs_fp_max=hi, vs_fp_sd=sd, vs_fp_trials=json.dumps(ratios),
                         AB_vs_fp=median(direction["AB"]), BA_vs_fp=median(direction["BA"]),
                         delta_us_vs_fp=median(deltas), paired_delta_us=json.dumps(deltas)))
    gpu.clear()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--module", required=True, type=Path)
    p.add_argument("--name", default="down-ops")
    p.add_argument("--gguf-py", required=True, type=Path)
    args = p.parse_args()
    if not args.name or args.name in (".", "..") or Path(args.name).name != args.name:
        p.error("supply a new directory name below iqfix")
    root = args.root.resolve()
    out = root/"iqfix"/args.name
    assets = load(root/"unsloth"/"assets.json")
    plan = entries(root, assets)
    gguf = reader(args.gguf_py)
    telemetry = Path(load(root/"v35.json")["telemetry"])
    isa, modules = inspect(root/"iqfix"/"linked", args.module.resolve())
    out.mkdir()
    write(out/"isa.csv", list(isa.values()))
    print(len(plan), "cases, down only, preloaded FP16 SwiGLU, six paired blocks", flush=True)
    results = []
    gpu = RoutedDevice(modules[0][0])
    gpu.extra = []
    event = threading.Event()
    mon = threading.Thread(target=monitor, args=(event, telemetry, out), daemon=True)
    mon.start()
    try:
        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            kernel = load_modules(gpu, modules)
            for case in plan:
                try:
                    rows = run_case(gpu, kernel, gguf, assets, case, trace, isa)
                except Exception as exc:
                    emit(trace, phase="failed", capture=case[0].name, model=case[1], split=case[2],
                         layer=case[3], t=case[4], fmt=case[5], error=str(exc))
                    raise
                results.extend(rows)
                print(case[2], case[0].stem, case[5], [(r["mode"], round(r["vs_fp"], 4)) for r in rows],
                      flush=True)
    finally:
        event.set()
        mon.join(5)
        if results:
            write(out/"down.csv", results)
        try:
            for handle in reversed(gpu.extra):
                gpu.call("hipModuleUnload", handle)
        finally:
            gpu.close()


if __name__ == "__main__":
    main()
