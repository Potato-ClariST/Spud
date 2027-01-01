"""L0 comparison of V5 and pair-count specializations at fixed IQ3 routing.

Use --dry-run to verify ISA, captures and descriptor partitions without HIP.
All controls come from the prior executable. No model or dispatch changes.
"""
import argparse
import ctypes as ct
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import median, stdev
import sys
import threading
import time

import numpy as np

spec = spec_from_file_location("resident_bench", Path(__file__).with_name("bench.py"))
b = module_from_spec(spec)
spec.loader.exec_module(b)
from fair import metadata, signatures

SYMBOLS = ("inline", "short", "narrow", "middle", "wide")
MODES = ("fp", "int8", "inline", "ordered", "split_control", "split_short",
         "split_two", "split_three", "split_narrow")


def inspect(folder):
    for r in b.read(folder / "modules.csv"):
        if b.sha(r["Path"]) != r["Hash"].lower():
            raise ValueError("changed build input: " + r["Path"])
    module = folder / "balanced.hsaco"
    notes = module.with_suffix(".notes").read_text()
    asm = module.with_suffix(".isa").read_text()
    m = metadata(notes)
    rows = []
    for q in (10, 12):
        for name in SYMBOLS:
            k = f"balanced_{name}_{q}"
            rec = m[k]
            body = asm.split("<"+k+">:", 1)[1].split("\n\n", 1)[0]
            row = dict(kernel=k, wave=rec["wavefront_size"], vgpr=rec["vgpr_count"], sgpr=rec["sgpr_count"],
                       lds=rec["group_segment_fixed_size"], private=rec["private_segment_fixed_size"],
                       spill=rec["vgpr_spill_count"]+rec["sgpr_spill_count"],
                       scratch=body.count("scratch_"), wmma=body.count("v_wmma_i32_16x16x16_iu8"),
                       global_load=body.count("global_load"), waits=body.count("s_wait_loadcnt"))
            if (row["wave"] != 32 or not row["wmma"] or "v_wmma_f32" in body
                    or row["private"] or row["spill"] or row["scratch"]):
                raise ValueError(f"review ISA before use: {row}")
            rows.append(row)
    return module, signatures(notes), rows


def partition(desc):
    # Mirror Plan's split table buckets. Only descriptors move. Pair IDs,
    # output offsets, physical expert slots and the source rows stay fixed.
    if not len(desc) or not np.all((desc[:, 2] > 0) & (desc[:, 2] <= 64)):
        raise ValueError("invalid width")
    bucket = np.searchsorted([16, 32], desc[:, 2])
    order = np.argsort(bucket, kind="stable")
    ordered = np.ascontiguousarray(desc[order])
    if not np.array_equal(ordered[np.argsort(order)], desc):
        raise ValueError("descriptor permutation")
    short, middle, wide = np.bincount(bucket, minlength=3).tolist()
    return ordered, ((0, short), (short, middle), (short+middle, wide))


def jobs_for(gpu, launch, info, x, groups, inv, weights, isa):
    src = gpu.upload(x)
    t, q = len(x), b.FORMATS[info["fmt"]]
    half, compact = gpu.buf(t*4096), gpu.buf(t*2176)
    fp = gpu.kernel("p16_pack_pairs", (t, 1), 256, src, half, 2048, 2048, t)
    iq = launch("linked", "iq3_pack_rows", (8, (t+15)//16), 512, src, compact, 2048, t)
    jobs = {key: [fp if key == "fp" else iq] for key in MODES}
    outputs = []
    for desc, pairs, slots in groups:
        ordered, chunks = partition(desc)
        g, u = [gpu.upload(np.ascontiguousarray(w[inv[slots]])) for w in weights]
        raw, table, ids = gpu.upload(desc), gpu.upload(ordered), gpu.upload(pairs)
        n = len(pairs)
        y = gpu.buf(n*1024)
        outputs.append((y, n))

        def op(name, ptr, start, length):
            linked = name in ("fp", "int8")
            threads = 64 if name == "narrow" else 128
            prefix = {"fp": "fp_fast", "int8": "input_fast"}.get(name, "balanced_"+name)
            symbol = f"{prefix}_{q}"
            fn = launch("linked" if linked else "new", symbol, (1024//threads, length), threads,
                        g, u, half if name == "fp" else compact, y, 2048, 512, n, t,
                        b.P(ptr.value+12*start), ids)
            if not linked:
                isa[symbol]["blocks_per_cu_limit"] = fn.blocks_per_cu
            return fn

        for mode in ("fp", "int8", "inline"):
            jobs[mode].append(op(mode, raw, 0, len(desc)))
        jobs["ordered"].append(op("int8", table, 0, len(desc)))
        # Short specialization vs V5 on the unsplit suffix. Other variants
        # have the same three grid boundaries and differ only in the kernels.
        start = chunks[0][1]
        if len(desc) > start:
            jobs["split_short"].append(op("int8", table, start, len(desc)-start))
        if start:
            jobs["split_short"].append(op("short", table, 0, start))
        for mode, names in (("split_control", ("int8", "int8", "int8")),
                            ("split_two", ("short", "middle", "int8")),
                            ("split_three", ("short", "middle", "wide")),
                            ("split_narrow", ("narrow", "middle", "wide"))):
            # Longest first within a slab. Skip empty buckets.
            for i in (2, 1, 0):
                first, count = chunks[i]
                if count:
                    jobs[mode].append(op(names[i], table, first, count))
    return jobs, outputs


def validate(gpu, jobs, outputs, hashes, slab_refs):
    for mode, seq in jobs.items():
        arm = "fp" if mode == "fp" else "int8"
        for dest, n in outputs:
            gpu.call("hipMemset", dest, 255, b.N(n*1024))
        gpu.elapsed(seq)
        gpu.check()
        whole = hashlib.sha256()
        for i, (dest, n) in enumerate(outputs):
            result = gpu.download(dest, (n, 512), np.float16)
            if not np.isfinite(result).all() or b.digest_bytes(result) != slab_refs[i][arm+"_sha256"]:
                raise ValueError(f"unwritten or changed result in {mode} slab {i}")
            whole.update(result)
        if whole.hexdigest() != hashes[arm]:
            raise ValueError("linked output mismatch: " + mode)


def summarize(info, jobs, times):
    common = {k: info[k] for k in ("fmt", "t", "layer", "split", "capture_sha256")}
    paired, summary = [], []
    for mode in jobs:
        xs = [times["all", mode, i] for i in range(b.ROUNDS)]
        row = dict(common, mode=mode, split_table=mode.startswith("split") or mode == "ordered",
                   launches=len(jobs[mode]), rounds=b.ROUNDS, host_us=median(xs),
                   min_us=min(xs), max_us=max(xs), sd_us=stdev(xs), pairs_per_s=info["pairs"]*1e6/median(xs))
        for control in ("int8", "fp"):
            if control == mode:
                continue
            ratios, saved = [], []
            by_order = {"AB": [], "BA": []}
            for i, x in enumerate(xs):
                a = times["all", control, i]
                seq = b.order(jobs, i)
                order = "AB" if seq.index(control) < seq.index(mode) else "BA"
                ratios.append(a/x)
                saved.append(a-x)
                by_order[order].append(a/x)
                paired.append(dict(common, base=control, candidate=mode, block=i+1, order=order,
                                   a_us=a, b_us=x, ratio=a/x, saved_us=a-x))
            row.update({k+"_"+control: v for k, v in dict(
                vs=median(ratios), lo=min(ratios), hi=max(ratios), sd=stdev(ratios),
                wins=sum(r > 1 for r in ratios), saved_us=median(saved),
                ab=median(by_order["AB"]), ba=median(by_order["BA"])).items()})
        summary.append(row)
    return paired, summary


def main(root, folder, out, gguf_path, lengths, dry_run):
    out.mkdir(parents=True)
    start = time.time()
    linked, abi, refs, asset = b.inputs(root)
    module, candidate_abi, rows = inspect(folder)
    isa = {r["kernel"]: r for r in rows}
    prev = root / "pipeline/resident"
    done = b.load(prev / "complete.json")
    if done["measured"] != 16 or done["hashes"]["slabs.csv"] != b.sha(prev / "slabs.csv"):
        raise ValueError("missing or changed fixed-route slab references")
    ref = {(s["capture_sha256"], int(s["slab"])): s for s in b.read(prev / "slabs.csv")}
    gguf = b.reader(gguf_path)
    manifest = dict(command=sys.argv, driver=b.sha(__file__), helpers=b.sha(b.__file__),
                    linked=b.sha(linked), module=b.sha(module), model_manifest_sha256=asset["sha256"],
                    model_revision=asset["revision"], slab_refs=done["hashes"]["slabs.csv"],
                    start_unix=start, lengths=lengths, primary="paired host_us vs linked input_fast",
                    repetitions=b.ROUNDS, dry_run=dry_run, routing_timed=False,
                    descriptors_prebuilt=True, pcie_timed=False, pack_once=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    gpu, handles, thread = None, {}, None
    stop = threading.Event()
    captures, pairs, result = [], [], []
    try:
        if not dry_run:
            gpu = b.RoutedDevice(root / "direct/linked/kernels.hsaco")
            if "9070 XT" not in gpu.name:
                raise ValueError(gpu.name)
            for key, path in (("linked", linked), ("new", module)):
                handle = b.P()
                gpu.call("hipModuleLoad", ct.byref(handle), os.fsencode(path))
                handles[key] = handle
            gpu.abi.update(abi)
            gpu.abi.update({k: candidate_abi[k] for k in isa})
            telemetry = Path(b.load(root / "v35.json")["telemetry"])
            thread = threading.Thread(target=b.monitor, args=(stop, telemetry, out), daemon=True)
            thread.start()

        def launch(key, *args):
            gpu.module, old = handles[key], gpu.module
            try:
                return gpu.kernel(*args)
            finally:
                gpu.module = old

        with (out / "timings.jsonl").open("x", encoding="utf8") as stream:
            for path, layer, split in b.cases(root):
                if int(path.name.split("-")[1]) not in lengths:
                    continue
                info, slabs, x, groups, inv, weights, hashes = b.capture(path, layer, split, gguf, asset, refs)
                previous = [ref[info["capture_sha256"], i] for i in range(len(slabs))]
                counts = [0, 0, 0]
                for desc, current, saved in zip((v[0] for v in groups), slabs, previous, strict=True):
                    if any(current[k] != saved[k] for k in ("desc_sha256", "pairs_sha256", "experts_sha256")):
                        raise ValueError("changed descriptor or route")
                    _, pieces = partition(desc)
                    for i, (_, n) in enumerate(pieces):
                        counts[i] += n
                info.update(short=counts[0], middle=counts[1], wide=counts[2])
                if gpu:
                    jobs, outputs = jobs_for(gpu, launch, info, x, groups, inv, weights, isa)
                    validate(gpu, jobs, outputs, hashes, previous)
                    times = b.measure(gpu, {"all": jobs}, info, stream)
                    paired, summary = summarize(info, jobs, times)
                    gpu.clear()
                    pairs.extend(paired)
                    result.extend(summary)
                captures.append(info)
                print(info["fmt"], info["t"], layer, counts, flush=True)
        if len({r["capture_sha256"] for r in captures}) != 4*len(lengths):
            raise ValueError("incomplete case matrix")
    finally:
        stop.set()
        if thread:
            thread.join(5)
        for name, data in (("isa", rows), ("captures", captures), ("summary", result), ("paired", pairs)):
            b.write(out / (name+".csv"), data)
        if gpu:
            for handle in handles.values():
                gpu.call("hipModuleUnload", handle)
            gpu.close()
    done = dict(elapsed_s=time.time()-start, gpu=gpu.name if gpu else "N/A", dry_run=dry_run,
                captures=len(captures), modes=list(MODES), measured=len(result), guard_bytes=256,
                outputs_per_mode=sum(r["pairs"]*512 for r in captures) if gpu else 0,
                hashes={p.name: b.sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out / "complete.json").write_text(json.dumps(done, indent=2), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--module", type=Path, required=True, help="Build-Resident output directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gguf-py", type=Path, default=Path("F:/AI/llama.cpp/gguf-py"))
    ap.add_argument("--lengths", type=int, choices=b.LENGTHS, nargs="+", default=b.LENGTHS)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    main(a.root.resolve(), a.module.resolve(), a.out.resolve(), a.gguf_py, a.lengths, a.dry_run)
