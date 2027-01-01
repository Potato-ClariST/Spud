"""Replay IQ3 gate/up on the captured resident and upload tables separately.

Weights in both groups are preloaded. No transfers, overlap, routing or other
inference stages are timed. Run --dry-run for a CPU-only input/coverage audit.
"""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median, stdev
import sys
import threading
import time

import numpy as np

# live_prefill imports the original tests/wmma/bench.py by module name.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from direct_check import verify
from fair import FORMATS, N, P, cases, digest_bytes, load, matrices, monitor, parse, reader, sha, write
from iqfix_series import read
from routed import RoutedDevice
from weights import checked

LENGTHS = (473, 1435, 2060, 8192)
ROUNDS = 6
ARMS = ("fp", "int8")
# Fixed counts within each stage. Isolated pack is amortized over 16 launches.
REPEATS = {"pack": 16, "resident": 1, "uploads": 1, "all": 1}


def inputs(root):
    d = root / "direct"
    module, abi = verify(d)
    validated = load(d / "replay/validated.json")
    linked = d / "replay/linked.csv"
    for key, path in {"exe": d / "spud-prefill.exe", "records": linked,
                      "object": module, "isa": d / "isa-check.csv"}.items():
        if sha(path) != validated[key]:
            raise ValueError("linked replay changed: " + key)
    records = read(linked)
    refs = {r["capture_sha256"]: r for r in records}
    if len(records) != 24 or len(refs) != 24 or validated["layers"] != 24:
        raise ValueError("incomplete linked replay")
    asset = load(root / "unsloth/assets.json")["v35-iq3s"]
    path = Path(asset["path"])
    checked(path, asset["size"], asset["modified_ns"])
    with path.open("rb") as f:
        if digest_bytes(f.read(asset["data_start"])) != asset["header_sha256"]:
            raise ValueError("GGUF header changed")
    return module, abi, refs, asset


def capture(path, layer, split, gguf, asset, refs):
    x, slabs, inv, header = parse(path)
    fmt, weights, _ = matrices(gguf, asset, layer, inv, header)
    t = len(x)
    ident = sha(path)
    ref = refs[ident]
    if (x.shape != (t, 2048) or FORMATS[fmt] not in (10, 12)
            or (ref["fmt"], int(ref["t"]), int(ref["layer"]), ref["split"]) != (fmt, t, layer, split)
            or int(ref["checked"]) != 8*t*512 or ref["same_oracle"] != "True"):
        raise ValueError(f"unexpected capture {path}")
    # capture.inc.rs writes self.resident first, then one table per upload.
    slots = np.concatenate([order for _, _, order in slabs])
    if (len(slabs) < 2 or any(not len(desc) for desc, _, _ in slabs)
            or slots.min() < 0 or slots.max() >= 256 or len(set(slots)) != len(slots)):
        raise ValueError(f"incorrect placement {path}")
    common = dict(fmt=fmt, t=t, layer=layer, split=split, capture_sha256=ident)
    rows = []
    for i, (desc, pairs, order) in enumerate(slabs):
        counts = np.bincount((pairs & 255).astype(int))
        active = counts[counts > 0]
        waves = int(((desc[:, 2] + 15) // 16).sum())
        rows.append(dict(common, slab=i, group="uploads" if i else "resident",
                         slots=len(order), active=len(active), pairs=len(pairs),
                         pairs_per_active_p50=median(active.tolist()),
                         pairs_in_experts_le16=int(active[active <= 16].sum()),
                         descriptors=len(desc), panels16=waves, fill=len(pairs)/(waves*16),
                         pairs_sha256=digest_bytes(pairs), desc_sha256=digest_bytes(desc),
                         experts_sha256=digest_bytes(inv[order].astype("<u4"))))
    info = dict(common, metadata_sha256=sha(path.with_suffix(".txt")), x_sha256=digest_bytes(x),
                resident_slots=rows[0]["slots"], resident_pairs=rows[0]["pairs"],
                resident_share=rows[0]["pairs"]/(8*t), uploads=len(rows)-1, pairs=8*t,
                expected_fp_sha256=ref["fp_sha256"], expected_int8_sha256=ref["int8_sha256"])
    return info, rows, x, slabs, inv, weights, {k: ref[k+"_sha256"] for k in ARMS}


def schedule(pack, ops):
    # Only the two mixed arms pay for both input layouts. Repack is a
    # diagnostic counterfactual, not the production baseline.
    plan = {s: {} for s in REPEATS}
    for arm in ARMS:
        plan["pack"][arm] = [pack[arm]]
        for stage, jobs in (("resident", ops[arm][:1]), ("uploads", ops[arm][1:]),
                            ("all", ops[arm])):
            plan[stage][arm] = [pack[arm], *jobs]
            plan[stage][arm+"_reuse"] = jobs
        plan["all"][arm+"_repack"] = [j for op in ops[arm] for j in (pack[arm], op)]
    for name, a, b in (("resident_int8", "int8", "fp"), ("uploads_int8", "fp", "int8")):
        plan["all"][name] = [pack[a], ops[a][0], pack[b], *ops[b][1:]]
    # Keep the two primary arms adjacent. Reversing the whole list alternates
    # every contrast, including those sharing a control, on every block.
    names = (*ARMS, "resident_int8", "uploads_int8", "fp_reuse", "int8_reuse", "fp_repack", "int8_repack")
    return {s: {k: jobs[k] for k in names if k in jobs} for s, jobs in plan.items()}


def prepare(gpu, kernel, info, x, slabs, inv, weights):
    src, t = gpu.upload(x), len(x)
    buffers = {"fp": gpu.buf(t*4096), "int8": gpu.buf(t*2176)}
    pack = {"fp": gpu.kernel("p16_pack_pairs", (t, 1), 256, src, buffers["fp"], 2048, 2048, t),
            "int8": kernel("iq3_pack_rows", (8, (t+15)//16), 512, src, buffers["int8"], 2048, t)}
    ops = {k: [] for k in ARMS}
    outputs = []
    for desc, pairs, order in slabs:
        g, u = [gpu.upload(np.ascontiguousarray(w[inv[order]])) for w in weights]
        dt, pt = gpu.upload(desc), gpu.upload(pairs)
        n = len(pairs)
        y = gpu.buf(n*1024)  # Each slab has independent 256-byte prefix/suffix guards.
        outputs.append((y, n))
        for arm, prefix in (("fp", "fp_fast_"), ("int8", "input_fast_")):
            symbol = prefix + str(FORMATS[info["fmt"]])
            ops[arm].append(kernel(symbol, (8, len(desc)), 128, g, u, buffers[arm], y,
                                   2048, 512, n, t, dt, pt))
    return schedule(pack, ops), outputs


def validate(gpu, plan, outputs, expected, rows):
    # Anchor per-slab hashes in the prior complete linked replay. Check each
    # mixed, subset and reuse arm against the matching per-precision hashes.
    def run(stage, mode):
        indices = {"resident": range(1), "uploads": range(1, len(outputs))}.get(stage, range(len(outputs)))
        for i in indices:
            y, n = outputs[i]
            gpu.call("hipMemset", y, 255, N(n*1024))
        gpu.elapsed(plan[stage][mode])
        gpu.check()
        whole = hashlib.sha256()
        for i in indices:
            y, n = outputs[i]
            data = gpu.download(y, (n, 512), np.float16)
            if not np.isfinite(data).all():
                raise ValueError(f"invalid output {stage}/{mode}, slab {i}")
            whole.update(data)
            arm = mode.split("_")[0]
            if mode in ("resident_int8", "uploads_int8"):
                arm = "int8" if mode.startswith(rows[i]["group"]) else "fp"
            key = arm + "_sha256"
            h = digest_bytes(data)
            if stage == "all" and mode in ARMS:
                rows[i][key] = h
            elif rows[i][key] != h:
                raise ValueError(f"changed output {stage}/{mode}, slab {i}")
        if stage == "all" and mode in ARMS and whole.hexdigest() != expected[mode]:
            raise ValueError(f"linked output changed for {mode}")

    for arm in ARMS:
        run("all", arm)
    for stage in ("all", "resident", "uploads"):
        for mode in plan[stage]:
            if stage != "all" or mode not in ARMS:
                run(stage, mode)


def order(keys, block):
    keys = list(keys)
    return keys[::-1] if block % 2 else keys


def measure(gpu, plan, info, stream):
    timings = {}
    for i in range(ROUNDS):
        for stage in order(plan, i):
            names = order(plan[stage], i)
            for name in names:
                jobs = plan[stage][name]
                repeat = REPEATS[stage]
                start = time.time()
                warm = gpu.elapsed(jobs)
                trials = [gpu.elapsed(jobs, repeat) for _ in range(3)]
                if not all(math.isfinite(s["host_us"]) and s["host_us"] > 0 for s in trials):
                    raise ValueError("invalid host timer")
                elapsed = median(s["host_us"] for s in trials)
                timings[stage, name, i] = elapsed
                row = dict(capture_sha256=info["capture_sha256"], stage=stage, mode=name,
                           block=i+1, order=names, start_unix=start, repeat=repeat,
                           launches=[j.name for j in jobs], warm=warm, trials=trials, host_us=elapsed)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            gpu.check()
    return timings


def contrasts():
    yield "pack", "fp", "int8"
    for stage in ("resident", "uploads", "all"):
        yield stage, "fp", "int8"
        yield stage, "fp_reuse", "int8_reuse"
        for k in ARMS:
            yield stage, k, k+"_reuse"
    for k in ("resident_int8", "uploads_int8"):
        yield "all", "fp", k
    for k in ARMS:
        yield "all", k+"_repack", k


def summarize(info, plan, timings):
    common = {k: info[k] for k in ("fmt", "t", "layer", "split", "capture_sha256")}
    units = dict(pack=info["t"], resident=info["resident_pairs"],
                 uploads=info["pairs"]-info["resident_pairs"], all=info["pairs"])
    summary, pairs = [], []
    conversion = dict(common, resident_share=info["resident_share"], uploads=info["uploads"])
    for stage, base, candidate in contrasts():
        group = dict(common, stage=stage, base=base, candidate=candidate)
        rows = []
        for i in range(ROUNDS):
            a, b = timings[stage, base, i], timings[stage, candidate, i]
            names = order(plan[stage], i)
            direction = "AB" if names.index(base) < names.index(candidate) else "BA"
            rows.append(dict(group, block=i+1, order=direction, a_us=a, b_us=b,
                             ratio=a/b, saved_us=a-b))
        pairs.extend(rows)
        a, b, ratios, delta = [[r[k] for r in rows] for k in ("a_us", "b_us", "ratio", "saved_us")]
        summary.append(dict(group, n=len(rows), a_us=median(a), a_min=min(a), a_max=max(a),
                            b_us=median(b), b_min=min(b), b_max=max(b),
                            ratio=median(ratios), min_ratio=min(ratios), max_ratio=max(ratios),
                            sd_ratio=stdev(ratios), wins=sum(x > 1 for x in ratios),
                            ab_ratio=median(r["ratio"] for r in rows if r["order"] == "AB"),
                            ba_ratio=median(r["ratio"] for r in rows if r["order"] == "BA"),
                            saved_us=median(delta), min_saved_us=min(delta), max_saved_us=max(delta),
                            unit="rows" if stage == "pack" else "pairs", count=units[stage],
                            a_per_s=units[stage]*1e6/median(a), b_per_s=units[stage]*1e6/median(b)))
        if (base.startswith("fp") and candidate in ("int8", "int8_reuse")) or candidate.endswith("_int8"):
            prefix = stage + "_" + candidate
            conversion[prefix+"_ratio"] = median(ratios)
            conversion[prefix+"_saved_us"] = median(delta)
    for arm in ARMS:
        full = [timings["all", arm, i] for i in range(ROUNDS)]
        conversion[arm+"_all_us"] = median(full)
        conversion[arm+"_pack_us"] = median(timings["pack", arm, i] for i in range(ROUNDS))
        conversion[arm+"_isolated_pack_pct"] = median(
            100*timings["pack", arm, i]/full[i] for i in range(ROUNDS))
        # Preserve negative observations. Sync/cache costs make isolated
        # pack timings and marginal wall-time differences non-additive.
        conversion[arm+"_marginal_pack_pct"] = median(
            100*(full[i]-timings["all", arm+"_reuse", i])/full[i] for i in range(ROUNDS))
        conversion[arm+"_sharing_saved_us"] = median(
            timings["all", arm+"_repack", i]-full[i] for i in range(ROUNDS))
    return summary, pairs, conversion


def main(root, out, gguf_py, dry_run):
    out.mkdir(parents=True)
    started = time.time()
    d = root / "direct"
    module, abi, refs, asset = inputs(root)
    base = d / "linked/kernels.hsaco"
    gguf = reader(gguf_py)
    manifest = dict(command=sys.argv, start_unix=started, driver_sha256=sha(__file__),
                    python=sys.version, numpy=np.__version__, dry_run=dry_run, preloaded=True,
                    linked=load(d / "replay/validated.json"), kernels_sha256=sha(base),
                    gguf_manifest_sha256=asset["sha256"], gguf_header_sha256=asset["header_sha256"],
                    revision=asset["revision"], rounds=ROUNDS, repeats=REPEATS,
                    guard_bytes=256, primary="paired synchronized host_us, median of three",
                    includes_pcie=False, includes_routing=False, includes_inference=False)
    selected = [(p, l, s) for p, l, s in cases(root) if int(p.name.split("-")[1]) in LENGTHS]
    directories = {p.parent.parent for p, _, _ in selected}
    manifest["capture_sources"] = {
        folder.name: dict(exe=load(folder/"run.json")["exe_sha256"], run_sha256=sha(folder/"run.json"),
                          worker_sha256=sha(folder/"live/worker.log")) for folder in sorted(directories)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    captures, slabs, summary, paired, conversion = [], [], [], [], []
    gpu, handle, thread = None, P(), None
    stop = threading.Event()
    try:
        if not dry_run:
            gpu = RoutedDevice(base)
            gpu.call("hipModuleLoad", ct.byref(handle), os.fsencode(module))
            gpu.abi.update(abi)
            if "9070 XT" not in gpu.name:
                raise ValueError("unexpected test GPU: " + gpu.name)
            telemetry = Path(load(root / "v35.json")["telemetry"])
            thread = threading.Thread(target=monitor, args=(stop, telemetry, out), daemon=True)
            thread.start()

        def kernel(*args):
            gpu.module, original = handle, gpu.module
            try:
                return gpu.kernel(*args)
            finally:
                gpu.module = original

        with (out / "timings.jsonl").open("x", encoding="utf8") as stream:
            for path, layer, split in selected:
                info, rows, x, groups, inv, weights, hashes = capture(path, layer, split, gguf, asset, refs)
                info["capture_source"] = path.parent.parent.name
                if gpu:
                    plan, outputs = prepare(gpu, kernel, info, x, groups, inv, weights)
                    validate(gpu, plan, outputs, hashes, rows)
                    times = measure(gpu, plan, info, stream)
                    result, pairs, gain = summarize(info, plan, times)
                    gpu.clear()
                    summary.extend(result)
                    paired.extend(pairs)
                    conversion.append(gain)
                captures.append(info)
                slabs.extend(rows)
                print(info["fmt"], info["t"], layer, f'{info["resident_share"]:.2%}',
                      "checked" if dry_run else f'{gain["all_int8_ratio"]:.3f}x', flush=True)
        want = {(t, f, s) for t in LENGTHS for f in ("IQ3_XXS", "IQ3_S") for s in ("repeat", "fresh")}
        if (len(captures) != len(want) or len({r["capture_sha256"] for r in captures}) != len(want)
                or {(r["t"], r["fmt"], r["split"]) for r in captures} != want):
            raise ValueError("missing or duplicated capture")
    finally:
        stop.set()
        if thread:
            thread.join(5)
        for key, data in (("captures", captures), ("slabs", slabs), ("summary", summary),
                          ("paired", paired), ("conversion", conversion)):
            write(out / (key+".csv"), data)
        if gpu:
            if handle:
                gpu.call("hipModuleUnload", handle)
            gpu.close()
    done = dict(dry_run=dry_run, elapsed_s=time.time()-started, captures=len(captures),
                slabs=len(slabs), measured=len(conversion), gpu=gpu.name if gpu else "N/A",
                sensors=(out / "sensors.jsonl").exists() and not (out / "sensors.error").exists(),
                hashes={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out / "complete.json").write_text(json.dumps(done, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gguf-py", type=Path, default=Path("F:/AI/llama.cpp/gguf-py"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    main(args.root.resolve(), args.out.resolve(), args.gguf_py, args.dry_run)
