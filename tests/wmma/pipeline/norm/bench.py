"""L0 only. Compare Qwen4 prompt normalization and Q8 hyper-connection kernels.

Run from the repository root with a fresh --out directory. The HIP code
objects require .notes and .isa sidecars. --dry-run never opens a GPU.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench import metadata
from device import N, P
from replay import load, monitor, save, sha
from report import write
from routed import RoutedDevice, signatures


NORM, HC, CODE = "norm_pack_prompt", "prompt_hc_q8", "hc_code_prompt"
NORMS = ("normx_stream", "normx_pair", "normx_quad", "normx_reuse",
         "normx_coal", "normx_order", "normx_once", "normx_zip", "normx_wave")
GATES = ("hcx_read", "hcx_lds", "hcx_swap", "hcx_direct", "hcx_compact", "hcx_cols",
         "hcx_batch", "hcx_batch_cols")
# The old object is replayable explicitly. Its injection indexing failed,
# so it is not selected automatically and has no new implementation.
LEGACY = ("normx_fast",)
PTR, U32 = (8, "global_buffer"), (4, "by_value")
ABI = {NORM: [PTR]*6+[U32]*3, HC: [PTR]*6+[U32], CODE: [PTR, U32, PTR, U32]}


def digest(array):
    return hashlib.sha256(array).hexdigest()


def grid(name, n):
    if name in (NORM, "normx_stream", "normx_coal", "normx_order", "normx_once", *LEGACY):
        return 4*n, 1
    if name in ("normx_pair", "normx_zip"):
        return 2*n, 1
    if name == "normx_reuse":
        return 4*((n+1)//2), 1
    if name == "normx_wave":
        return (n+1)//2, 1
    if name in (CODE, "normx_quad"):
        return n, 1
    if name in ("hcx_batch", "hcx_batch_cols"):
        return 128, (n+255)//256
    if name in (HC, *GATES):
        return 128, (n+127)//128
    raise ValueError("unknown kernel "+name)


def orders(names, rounds):
    names = tuple(names)
    for i in range(rounds):
        j = (i//2) % len(names)
        order = names[j:] + names[:j]
        yield order[::-1] if i % 2 else order


def inspect(path, names):
    notes, isa = path.with_suffix(".notes"), path.with_suffix(".isa")
    text = notes.read_text(encoding="utf8")
    abi, fields = signatures(text), metadata(text)
    asm = isa.read_text(encoding="utf8")
    hashes = dict(module=str(path), module_sha256=sha(path), notes_sha256=sha(notes), isa_sha256=sha(isa))
    rows = []
    for name in names:
        kind = HC if name in (HC, *GATES) else CODE if name == CODE else NORM
        marker = "<"+name+">:"
        if abi.get(name) != ABI[kind] or asm.count(marker) != 1:
            raise ValueError(f"review ABI or symbol {path} {name}")
        body = asm.split(marker, 1)[1].split("\n\n", 1)[0]
        m = fields[name]
        row = dict(hashes, kernel=name, vgpr=m["vgpr_count"], sgpr=m["sgpr_count"],
                   wave=m["wavefront_size"], lds=m["group_segment_fixed_size"],
                   spills=m["sgpr_spill_count"]+m["vgpr_spill_count"],
                   private=m["private_segment_fixed_size"],
                   scratch=body.count("scratch_load")+body.count("scratch_store"),
                   i8_wmma=body.count("v_wmma_i32_16x16x16_iu8"),
                   barriers=body.count("s_barrier_signal"), global_loads=body.count("global_load"))
        if (row["wave"] != 32 or row["spills"] or row["private"] or row["scratch"]
                or (kind == HC) != bool(row["i8_wmma"]) or m["max_flat_workgroup_size"] < 256):
            raise ValueError(f"review codegen {row}")
        rows.append(row)
    return abi, rows


def weights(asset, prefix):
    path = Path(asset["path"])
    if path.stat().st_size != asset["size"]:
        raise ValueError(f"GGUF size changed {path}")
    arrays = {}
    with path.open("rb") as f:
        start = asset["data_start"]
        if digest(f.read(start)) != asset["header_sha256"]:
            raise ValueError(f"GGUF header changed {path}")
        for suffix, fmt, dims, dtype, count in (
                ("up", "Q8_0", [256, 8192], "u1", 8192*8*34),
                ("norm", "F32", [8192], "<f4", 8192)):
            key = f"{prefix}_{suffix}.weight"
            kind, shape, offset = asset["tensors"][key]
            if (kind, shape) != (fmt, dims) or offset < 0:
                raise ValueError(f"unexpected GGUF tensor {key}")
            f.seek(start+offset)
            arrays[suffix] = np.fromfile(f, dtype, count)
            if arrays[suffix].size != count:
                raise ValueError(f"truncated {key}")
    d = arrays["up"].reshape(-1, 34)[:, :2].view("<f2")
    if not np.isfinite(d).all() or not np.isfinite(arrays["norm"]).all():
        raise ValueError("non-finite GGUF weight")
    return arrays


def inputs(n, seed):
    rng = np.random.Generator(np.random.PCG64([seed, n]))
    x = rng.standard_normal((n, 4, 2048), dtype=np.float32)
    values = rng.standard_normal((n, 2048), dtype=np.float32)
    code = rng.standard_normal((n, 260), dtype=np.float32)
    # Include zero groups, signed zero, and markedly different RMS scales.
    values[0] = 0
    x[0, 0] = 0
    x[0, 1, :32] = -0.
    x[0, 2] *= 1.e-5
    x[0, 3] *= 500
    return x, values, code


def check_d4(raw, n):
    if raw.dtype != np.uint8 or raw.shape[1:] != (n+64, 144):
        raise ValueError("invalid D4 layout")
    if not np.all(raw[:, n:] == 0xa5):
        raise ValueError("wrote to D4 row padding")
    d = raw[:, :n, :16].view("<f4")
    if not np.isfinite(d).all() or (d < 0).any() or (raw[:, :n, 16:] == 128).any():
        raise ValueError("invalid D4 scales or codes")


def compare(name, got, ref):
    # Compare storage, including negative zero and every byte of padding.
    a, b = got.view("u1").ravel(), ref.view("u1").ravel()
    if not np.array_equal(a, b):
        bad = a != b
        pos = int(np.argmax(bad))
        raise ArithmeticError(f"{name} changed {bad.sum()} bytes, first {pos}: {a[pos]} != {b[pos]}")


def run_case(gpu, kernel, args, stage, n, names, tensors, trace):
    streams, values, code = inputs(n, args.seed)
    inject, hc = stage == "inject", stage == "hc"
    base = HC if hc else NORM
    seed = gpu.upload(streams)
    gain = gpu.upload(tensors["norm"])
    scales = gpu.buf(n*16)
    weights_q8 = gpu.upload(tensors["up"]) if hc else P()
    q = gpu.buf((n+64)*64*144)
    y = gpu.buf(n*2048*4) if hc else P()
    src = gpu.upload(values) if inject else P()
    coeff = gpu.upload(code) if inject or hc else P()
    # Feed production write gates to norm and production D4 activations
    # and RMS scales to the up projection. None of this is timed.
    if hc:
        gpu.elapsed([kernel(NORM, n, seed, P(), P(), gain, scales, q, 2048, 1, n+64)])
        gpu.check()
        q = gpu.buf((n+64)*2*144)
    if inject or hc:
        gpu.elapsed([kernel(CODE, n, coeff, 1, q, n+64)])
        gpu.check()
        check_d4(gpu.download(q, (2, n+64, 144), np.uint8), n)
    immutable = {"streams_seed": (seed, streams), "gain": (gain, tensors["norm"])}
    if hc:
        immutable.update(weights=(weights_q8, tensors["up"]),
                         q=(q, gpu.download(q, (2, n+64, 144), np.uint8)),
                         scales=(scales, gpu.download(scales, (n, 4))))
    if inject:
        immutable.update(code=(coeff, gpu.download(coeff, code.shape)), values=(src, values))
    # Each timed injection owns a distinct copy of the original streams.
    # Replaying in place without restoring this state would change the input.
    slots = [gpu.buf(streams.nbytes) for _ in range(args.repeat)] if inject else [seed]
    jobs = {}
    for name in (base, *names):
        if hc:
            seq = [kernel(name, n, weights_q8, q, seed, gain, scales, y, n)]
        else:
            seq = [kernel(name, n, x, coeff, src, gain, scales, q, 2048, 1, n+64) for x in slots]
        jobs[name] = seq if inject else seq*args.repeat

    info = dict(stage=stage, t=n, control=base, gpu=gpu.name, guard_bytes_each_side=256,
                **{k+"_sha256": digest(a) for k, (_, a) in immutable.items()})
    reference = {}
    hashes = {}

    def sample(name, warm=False):
        seq = jobs[name][:1] if warm else jobs[name]
        if inject:
            for x in slots[:len(seq)]:
                gpu.call("hipMemcpy", x, seed, N(streams.nbytes), 3)
        if hc:
            gpu.call("hipMemset", y, 255, N(n*2048*4))
        else:
            gpu.call("hipMemset", scales, 255, N(n*16))
            gpu.call("hipMemset", q, 0xa5, N((n+64)*64*144))
        result = gpu.elapsed(seq)
        gpu.check()
        return {k: v/len(seq) for k, v in result.items()}

    def check(warm):
        if hc:
            got = {"output": gpu.download(y, (n, 2048))}
        else:
            got = {"streams": gpu.download(slots[0], streams.shape),
                   "scales": gpu.download(scales, (n, 4)),
                   "q": gpu.download(q, (64, n+64, 144), np.uint8)}
        if not reference:
            for key, arr in got.items():
                if key == "q":
                    check_d4(arr, n)
                elif not np.isfinite(arr).all():
                    raise ValueError(f"non-finite reference {key}")
            if not hc and not inject:
                compare("unmodified streams", got["streams"], streams)
            reference.update(got)
            hashes.update({k+"_out_sha256": digest(a) for k, a in reference.items()})
        else:
            for key, arr in got.items():
                compare(key, arr, reference[key])
        if inject and not warm:
            for x in slots[1:]:
                compare("injected streams", gpu.download(x, streams.shape), reference["streams"])

    def execute(name, iteration, order):
        first = iteration == 0
        row = dict(info, kernel=name, grid=grid(name, n), blocks_per_cu=jobs[name][0].blocks_per_cu,
                   phase="validation" if first else "paired", round=iteration, position=order.index(name),
                   order="control" if name == base else "AB" if order.index(base) < order.index(name) else "BA",
                   sequence=order, repeat=1 if first else args.repeat, start_unix=time.time())
        try:
            row["warm"] = sample(name, True)
            check(True)
            if not first:
                row["times"] = []
                for _ in range(3):
                    row["times"].append(sample(name))
                    check(False)
                if any(not 0 < v["host_us"] < math.inf for v in row["times"]):
                    raise ValueError("invalid host timing")
                row["host_us"] = median(v["host_us"] for v in row["times"])
                if all(0 < v["event_us"] <= v["host_us"] for v in row["times"]):
                    row["event_us"] = median(v["event_us"] for v in row["times"])
            row.update(**hashes, status="recorded", bitwise=True, guard_ok=True)
            return row
        except Exception as exc:
            row.update(status="failed", error=str(exc))
            raise
        finally:
            row["end_unix"] = time.time()
            print(json.dumps(row, allow_nan=False), file=trace, flush=True)

    failed = []
    for name in list(jobs):
        try:
            execute(name, 0, list(jobs))
        except ArithmeticError as exc:
            if name == base:
                raise
            failed.append(dict(info, kernel=name, status="failed", bitwise=False, error=str(exc)))
            del jobs[name]
    paired = {name: [] for name in jobs}
    for i, order in enumerate(orders(jobs, args.rounds), 1):
        for name in order:
            paired[name].append(execute(name, i, order))
    for name, (addr, arr) in immutable.items():
        compare("input "+name, gpu.download(addr, arr.shape, arr.dtype), arr)
    gpu.clear()
    summary = []
    baseline = [r["host_us"] for r in paired[base]]
    for name, observations in paired.items():
        times = [r["host_us"] for r in observations]
        ratios = [a/b for a, b in zip(baseline, times, strict=True)]
        deltas = [b-a for a, b in zip(baseline, times, strict=True)]
        row = dict(info, **hashes, kernel=name, blocks_per_cu=jobs[name][0].blocks_per_cu,
                   rounds=len(times), us=median(times), min_us=min(times), max_us=max(times),
                   sd_us=stdev(times) if len(times)>1 else None, trials_us=json.dumps(times),
                   vs_control=median(ratios), vs_control_min=min(ratios), vs_control_max=max(ratios),
                   delta_us=median(deltas), paired_delta_us=json.dumps(deltas), paired_ratios=json.dumps(ratios),
                   bitwise=True, guard_ok=True, status="recorded")
        for key in ("AB", "BA"):
            values = [v for v, obs in zip(ratios, observations, strict=True) if obs["order"] == key]
            row[key+"_ratio"] = median(values) if values else None
        summary.append(row)
    return summary+failed


def table(path):
    with path.open(encoding="utf8") as src:
        for line in src:
            row = json.loads(line)
            warm, times = row.pop("warm", None), row.pop("times", [])
            row.pop("host_us", None)
            row.pop("event_us", None)
            if warm:
                yield dict(row, sample="warm", repeat=1, index=0, **warm)
            for i, v in enumerate(times, 1):
                yield dict(row, sample="measured", index=i, **v)
            if not warm:
                yield dict(row, sample="failed")


def sequence(text, convert=str):
    values = [convert(v.strip()) for v in text.split(",")]
    if not values or len(values) != len(set(values)):
        raise ValueError("empty or duplicate values")
    return values


def run(args):
    tokens = sequence(args.tokens, int)
    stages = sequence(args.stages)
    module = args.module.resolve()
    available = signatures(module.with_suffix(".notes").read_text(encoding="utf8"))
    variants = (sequence(args.variants) if args.variants is not None
                else [v for v in NORMS+GATES if v in available])
    if (not all(2 <= t <= 4096 for t in tokens) or args.seed < 0
            or not 1 <= args.repeat <= 8 or args.rounds < 1 or (args.rounds > 1 and args.rounds % 2)
            or set(variants)-set(NORMS+GATES+LEGACY) or set(stages)-{"norm", "inject", "hc"}):
        raise ValueError("invalid tokens, repeat count, pairing, stage or variant")
    cases = []
    for n in tokens:
        for stage in stages:
            if stage == "hc" and n < 128:
                continue
            names = [v for v in variants if v in (GATES if stage == "hc" else NORMS+LEGACY)]
            if names:
                cases.append(dict(stage=stage, n=n, names=names))
    if not cases:
        raise ValueError("no applicable variants")
    control = (args.control or args.root/"direct/linked/kernels.hsaco").resolve()
    original = [NORM, CODE] + ([HC] if any(c["stage"] == "hc" for c in cases) else [])
    selected = sorted({v for c in cases for v in c["names"]})
    abi0, isa0 = inspect(control, original)
    abi1, isa1 = inspect(module, selected)
    catalog = args.root/"unsloth/assets.json"
    assets = load(catalog)
    prefix = "blk.0.hc_attn"
    tensors = weights(assets["v35-iq3s"], prefix)
    other = weights(assets["v35-q4"], prefix)
    identical = all(np.array_equal(tensors[k], other[k]) for k in tensors)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out/"isa.csv", isa0+isa1)
    plan = dict(cases=cases, seed=args.seed, rounds=args.rounds, repeat=args.repeat,
                dry_run=args.dry_run, command=sys.argv, driver_sha256=sha(__file__),
                control=str(control), module=str(module), control_sha256=sha(control), module_sha256=sha(module),
                numpy=np.__version__, model="v35-iq3s", catalog_sha256=sha(catalog), tensor_prefix=prefix,
                gguf_revision=assets["v35-iq3s"]["revision"], q4_same_tensors=identical,
                weights={k: digest(v) for k, v in tensors.items()}, q4_weights={k: digest(v) for k, v in other.items()},
                inputs="PCG64 synthetic activations, real GGUF weights, stock hc_code_prompt",
                primary="paired host_us per launch, median of 3 blocks; 1 warm launch excluded per arm",
                order="rotating forward/reverse; one shared control per stage, shape and round",
                reset="D2D streams copies before injection, distinct slot per launch, outside timer",
                validity="finite control, exact full outputs and D4 padding, guards, immutable input checks",
                limitation="red zones detect writes only; timings include Python HIP launch and synchronization")
    save(out/"plan.json", plan)
    print(len(cases), "cases,", args.rounds, "rounds, Q4 same tensors:", identical, flush=True)
    if args.dry_run:
        return
    telemetry = Path(load(args.root/"v35.json")["telemetry"])
    gpu = RoutedDevice(control)
    base_handle, variant_handle = gpu.module, P()
    stop = threading.Event()
    mon = threading.Thread(target=monitor, args=(stop, telemetry, out), daemon=True)
    mon.start()
    results = []
    start = time.time()
    try:
        if module != control:
            gpu.call("hipModuleLoad", ct.byref(variant_handle), os.fsencode(module))

        def kernel(name, n, *params):
            candidate = name in selected
            gpu.abi = abi1 if candidate else abi0
            gpu.module = variant_handle if candidate and module != control else base_handle
            return gpu.kernel(name, grid(name, n), 256, *params)

        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            for case in cases:
                group = run_case(gpu, kernel, args, **case, tensors=tensors, trace=trace)
                results.extend(group)
                print(case["stage"], case["n"],
                      [(r["kernel"], round(r.get("vs_control", 0), 4)) for r in group], flush=True)
        if any(r["status"] != "recorded" for r in results):
            raise ValueError("bitwise mismatch; see runs.jsonl")
    finally:
        stop.set()
        mon.join(5)
        try:
            save(out/"elapsed.json", dict(seconds=time.time()-start))
            write(out/"summary.csv", results)
            if (out/"runs.jsonl").is_file():
                write(out/"raw.csv", list(table(out/"runs.jsonl")))
        finally:
            gpu.module = base_handle
            try:
                if variant_handle.value:
                    gpu.call("hipModuleUnload", variant_handle)
            finally:
                gpu.close()


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--module", required=True, type=Path)
    p.add_argument("--control", type=Path, help="default: ROOT/direct/linked/kernels.hsaco")
    p.add_argument("--out", required=True, type=Path, help="new directory")
    p.add_argument("--tokens", "--t", default="768,512,524,128,129,127,2")
    p.add_argument("--stages", default="inject,hc,norm")
    p.add_argument("--variants", help="comma-separated names, default: current variants exported by --module")
    p.add_argument("--rounds", type=int, default=6, help="even number of paired rounds or 1 for exploration")
    p.add_argument("--repeat", type=int, default=4, help="launches per measured block")
    p.add_argument("--seed", type=int, default=29173)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(arguments())
