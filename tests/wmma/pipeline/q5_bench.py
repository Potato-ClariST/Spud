"""Replay Q5_K dense kernels against production on deterministic independent inputs.

The default measures matrix-only host time with resident weights. The stock
16-column activation pack runs before validation, outside the primary timer.
--include-pack additionally measures pack + projection. --rounds 1 is an
exploratory screen only. Each measured round uses one block per distinct arm.
"""
import argparse
import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median, stdev
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import metadata, read, reader
from code_bench import time_block
from device import N, P
from replay import load, monitor, sha
from report import write
from routed import RoutedDevice, signatures


MODEL = "v35-iq3s"
SHAPES = {"attn_qkv_gate": (2048, 12288), "ssm_out": (4096, 2048)}
PACK = "p16_pack"
BASE = "p16_q5"
FULL = BASE+"_full"
DEFAULT_TILE = (64, 512, 256)
PTR, U32 = (8, "global_buffer"), (4, "by_value")
ABI = {PACK: [PTR]*2+[U32]*3, "dense": [PTR]*3+[U32]*4}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def emit(stream, **record):
    print(json.dumps(record, allow_nan=False), file=stream, flush=True)


def vector(value, parse=str):
    values = [parse(v.strip()) for v in value.split(",") if v.strip()]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"empty or duplicate selection {value}")
    return values


def symbol(name):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z_0-9]*", name):
        raise ValueError(f"invalid variant {name}")
    return name if name.startswith("q5x_") else "q5x_"+name


def tiles(specs):
    result = {}
    for spec in specs:
        name, rows, tokens, threads = spec.split(":")
        key = symbol(name)
        rg, tg, nt = map(int, (rows, tokens, threads))
        if (key in result or min(rg, tg, nt) < 1 or rg % 16 or tg % 16
                or nt % 32 or nt > 1024):
            raise ValueError(f"invalid tile {spec}")
        result[key] = rg, tg, nt
    return result


def variants(requested, abi, exact=False):
    found = []
    for name in requested:
        if name not in abi:
            raise ValueError("missing kernel "+name)
        found.append(name)
        if not exact and not name.endswith("_full") and name+"_full" in abi:
            found.append(name+"_full")
    return list(dict.fromkeys(found))


def orders(labels, rounds):
    """The reverse half of each pair inverts every pairwise comparison."""
    labels = tuple(labels)
    if len(set(labels)) != len(labels) or not labels or rounds < 1 or (rounds > 1 and rounds % 2):
        raise ValueError("need distinct arms and either one or an even number of rounds")
    for i in range(rounds):
        offset = (i//2) % len(labels)
        seq = labels[offset:]+labels[:offset]
        yield seq if i % 2 == 0 else seq[::-1]


def activation(seed, layer, k, rows, t):
    # No hidden inference data. Avoid half subnormals in the X/16 pack so
    # the CPU layout/rounding check does not depend on denormal modes.
    rng = np.random.Generator(np.random.PCG64([seed, layer, k, rows, t]))
    x = rng.standard_normal((t, k), dtype=np.float32)
    np.clip(x, -8., 8., out=x)
    x[np.abs(x) < np.float32(1/1024)] = 0
    return x


def check_pack(x, words):
    t, k = x.shape
    if words.shape != (k//16, t, 16) or words.dtype != np.uint16:
        raise ValueError("packed FP16 shape")
    for offset in range(0, t, 256):
        block = x[offset:offset+256]
        ref = (block/np.float32(16)).astype("<f2").view("<u2").reshape(len(block), -1, 16)
        if not np.array_equal(ref.transpose(1, 0, 2), words[:, offset:offset+len(block)]):
            raise ValueError("FP16 activation pack differs from CPU layout")


def check_output(got, ref=None):
    if got.dtype != np.uint32 or (ref is not None and (got.shape != ref.shape or ref.dtype != got.dtype)):
        raise ValueError("FP32 output must be checked as raw uint32 bits")
    # Equality to the already finite baseline also rejects the NaN sentinel.
    if ref is not None and np.array_equal(got, ref):
        return
    bad = int(got.size-np.count_nonzero(np.isfinite(got.view("<f4"))))
    missing = int(np.count_nonzero(got == 0xffffffff)) if bad else 0
    changed = int(np.count_nonzero(got != ref)) if ref is not None else 0
    if changed or bad:
        raise ValueError(f"nonfinite={bad} sentinel={missing} changed={changed} sha256={digest(got)}")


@dataclass(frozen=True)
class Arm:
    module: Path
    kernel: str
    tile: tuple = DEFAULT_TILE

    def grid(self, k, rows, t):
        rg, tg, _ = self.tile
        if min(k, rows, t) <= 0 or k % 256 or rows % 64 or k*rows >= 2**32:
            raise ValueError("invalid Q5_K matrix")
        if self.kernel.endswith("_full") and (rows % rg or t % tg or k < 1024):
            return None
        return ((rows+rg-1)//rg, (t+tg-1)//tg)


def arms(control, groups, overrides, k, rows, t):
    unmasked = Arm(control, FULL)
    full = unmasked.grid(k, rows, t) is not None
    plan = {"fp": unmasked if full else Arm(control, BASE)}
    if full:
        plan["masked"] = Arm(control, BASE)
    for prefix, path, candidates in groups:
        for name in candidates:
            shape = overrides.get(name, overrides.get(name.removesuffix("_full"), DEFAULT_TILE))
            arm = Arm(path, name, shape)
            if arm.grid(k, rows, t) and arm not in plan.values():
                plan[prefix+name] = arm
    if not any(label.startswith("q5x_") for label in plan):
        return {}
    return plan


def read_isa(path, abi, requested):
    notes = path.with_suffix(".notes")
    isa = path.with_suffix(".isa")
    asm = isa.read_text(encoding="utf8")
    recs = metadata(notes.read_text(encoding="utf8"))
    hashes = dict(module=str(path), module_sha256=sha(path), notes_sha256=sha(notes), isa_sha256=sha(isa))
    result = {}
    for name, threads in requested.items():
        required = ABI[PACK if name == PACK else "dense"]
        if abi.get(name) != required or name not in recs:
            raise ValueError(f"wrong ABI {path.name} {name} {abi.get(name)}")
        marker = "<"+name+">:"
        start = asm.find(marker)
        if start < 0 or asm.find(marker, start+1) >= 0:
            raise ValueError("missing or ambiguous ISA "+name)
        end = asm.find("\n\n", start)
        body = asm[start:end if end >= 0 else len(asm)]
        m = recs[name]
        fp = body.count("v_wmma_f32_16x16x16_f16")
        i8 = body.count("v_wmma_i32_16x16x16_iu8")
        if (m["wavefront_size"] != 32 or (name != PACK) != bool(fp) or i8
                or m.get("max_flat_workgroup_size", threads) < threads):
            raise ValueError("unexpected Wave32 WMMA or launch bound "+name)
        result[path, name] = dict(hashes, kernel=name, threads=threads, wave=32, fp=fp, i8=i8,
                                  vgpr=m["vgpr_count"], sgpr=m["sgpr_count"],
                                  lds=m["group_segment_fixed_size"], private=m["private_segment_fixed_size"],
                                  spill=m["vgpr_spill_count"]+m["sgpr_spill_count"],
                                  scratch=body.count("scratch_load")+body.count("scratch_store"),
                                  loads=body.count("global_load"), waits=body.count("s_wait_loadcnt"))
    return result


def bind(gpu, control, abis, handles):
    handles[control] = gpu.module
    for path in abis:
        if path not in handles:
            handle = P()
            gpu.call("hipModuleLoad", ct.byref(handle), os.fsencode(path))
            handles[path] = handle

    def kernel(arm, grid, *args):
        # Two generations can export the same symbol with different machine code.
        gpu.module = handles[arm.module]
        gpu.abi = abis[arm.module]
        try:
            return gpu.kernel(arm.kernel, grid, arm.tile[2], *args)
        finally:
            gpu.module = handles[control]
            gpu.abi = abis[control]
    return kernel


def summary(measurements, info, jobs, isa, stages, hashes):
    rows = []
    for stage in stages:
        data = measurements[stage]
        base = [b["host_us"] for b in data["fp"]]
        for mode, timings in data.items():
            arm, job = jobs[mode]
            meta = isa[arm.module, arm.kernel]
            values = [b["host_us"] for b in timings]
            ratios = [a/b for a, b in zip(base, values, strict=True)]
            deltas = [b-a for a, b in zip(base, values, strict=True)]
            row = dict(info, mode=mode, stage=stage, kernel=arm.kernel, tile_rows=arm.tile[0],
                       tile_tokens=arm.tile[1], blocks_per_cu=job.blocks_per_cu,
                       module_sha256=meta["module_sha256"], vgpr=meta["vgpr"], sgpr=meta["sgpr"],
                       lds=meta["lds"], spill=meta["spill"], private=meta["private"], scratch=meta["scratch"],
                       rounds=len(values), exploratory=len(values) == 1, trials_us=json.dumps(values),
                       warm_us=json.dumps([b["warm"]["host_us"] for b in timings]),
                       us=median(values), min_us=min(values), max_us=max(values),
                       sd_us=stdev(values) if len(values)>1 else None,
                       vs_fp=median(ratios), vs_fp_min=min(ratios), vs_fp_max=max(ratios),
                       vs_fp_sd=stdev(ratios) if len(ratios)>1 else None,
                       vs_fp_trials=json.dumps(ratios), delta_us_vs_fp=median(deltas),
                       paired_delta_us=json.dumps(deltas), guard_ok=True, bitwise=True, changed=0,
                       nonfinite=0, output_sha256=hashes[mode])
            if mode != "fp":
                pairs = list(zip(orders(data, len(values)), ratios, strict=True))
                for direction, forward in (("AB", True), ("BA", False)):
                    selected = [v for order, v in pairs if (order.index("fp") < order.index(mode)) == forward]
                    row[direction+"_vs_fp"] = median(selected) if selected else None
            for label, other in data.items():
                if label == "masked" or label.startswith("previous_"):
                    ratio = [b["host_us"]/v for b, v in zip(other, values, strict=True)]
                    row["vs_"+label] = median(ratio)
                    row["vs_"+label+"_trials"] = json.dumps(ratio)
            rows.append(row)
    return rows


def measure(gpu, kernel, control, plans, isa, trace, info, weights, x, rounds, include_pack):
    t, k, rows = info["t"], info["k"], info["rows"]
    src, w = gpu.upload(x), gpu.upload(weights)
    half, y = gpu.buf(2*t*k), gpu.buf(4*t*rows)
    pack = kernel(Arm(control, PACK), ((t*k+2047)//2048, 1), src, half, k, k, t)
    gpu.call("hipMemset", half, 255, N(2*t*k))
    first = gpu.elapsed([pack])
    gpu.check()
    check_pack(x, gpu.download(half, (k//16, t, 16), np.uint16))
    info = dict(info, gpu=gpu.name, checked=t*rows, guard_bytes_each_side=256,
                control=plans["fp"].kernel, control_sha256=isa[control, PACK]["module_sha256"])
    emit(trace, **info, phase="pack_check", timing=first)
    jobs = {}
    for mode, arm in plans.items():
        op = kernel(arm, arm.grid(k, rows, t), w, half, y, rows, k, t, 0)
        jobs[mode] = arm, op
    ref = None
    hashes = {}

    def execute(mode, stage, **extra):
        nonlocal ref
        arm, op = jobs[mode]
        seq = [pack, op] if stage == "pack_matrix" else [op]
        data = dict(info, mode=mode, kernel=arm.kernel, stage=stage,
                    module_sha256=isa[arm.module, arm.kernel]["module_sha256"], **extra)
        try:
            gpu.call("hipMemset", y, 255, N(4*t*rows))
            data["start_unix"] = time.time()
            if stage == "validation":
                timing = gpu.elapsed(seq)
            else:
                timing = time_block(gpu, seq)
            data.update(end_unix=time.time(), timing=timing)
            if not all(0 < item["host_us"] < math.inf for item in
                       (timing, timing.get("warm", timing), *timing.get("times", []))):
                raise ValueError("non-positive or non-finite host timing")
            gpu.check()
            got = gpu.download(y, (t, rows), np.uint32)
            check_output(got, ref)
            if ref is None:
                ref = got
                hashes["fp"] = digest(got)
            hashes[mode] = hashes["fp"]
            emit(trace, **data, output_sha256=hashes[mode], guard_ok=True, bitwise=True, status="recorded")
            return timing
        except Exception as exc:
            emit(trace, **data, status="failed", error=str(exc))
            raise

    for label in plans:
        execute(label, "validation", phase="first_use")
    stages = ["matrix", "pack_matrix"] if include_pack else ["matrix"]
    timings = {s: {m: [] for m in plans} for s in stages}
    for i, sequence in enumerate(orders(plans, rounds)):
        for stage in (stages if i%2 == 0 else reversed(stages)):
            for j, label in enumerate(sequence):
                orientation = "ref" if label == "fp" else "AB" if j > sequence.index("fp") else "BA"
                timing = execute(label, stage, phase="paired", round=i+1, position=j,
                                 sequence=sequence, order=orientation)
                timings[stage][label].append(timing)
    check_pack(x, gpu.download(half, (k//16, t, 16), np.uint16))
    result = summary(timings, info, jobs, isa, stages, hashes)
    gpu.clear()
    return result


def prepare(args):
    module = args.module.resolve()
    control = (args.control or module).resolve()
    previous = args.previous.resolve() if args.previous else None
    if args.previous_variants and not previous:
        raise ValueError("--previous-variants needs --previous")
    if args.seed < 0 or args.layer < 0:
        raise ValueError("negative seed or layer")
    tokens = vector(args.tokens, int)
    if not all(1 <= t <= 8192 for t in tokens):
        raise ValueError("T must be between 1 and 8192")
    roles = vector(args.projections)
    asset_file = args.root/"unsloth"/"assets.json"
    asset = load(asset_file)[MODEL]
    weights = {}
    for role in roles:
        if role not in SHAPES:
            raise ValueError("unknown projection "+role)
        tensor = f"blk.{args.layer}.{role}.weight"
        k, rows = SHAPES[role]
        fmt, dims, off = asset["tensors"][tensor]
        if (fmt != "Q5_K" or dims != [k, rows] or off < 0
                or asset["data_start"]+off+k*rows//256*176 > asset["size"]):
            raise ValueError("wrong GGUF matrix "+tensor)
        weights[tensor] = (k, rows)
    if Path(asset["path"]).stat().st_size != asset["size"]:
        raise ValueError("GGUF file size changed")
    with Path(asset["path"]).open("rb") as f:
        header_sha = digest(f.read(asset["data_start"]))
    if header_sha != asset["header_sha256"]:
        raise ValueError("GGUF header does not match the indexed tensor offsets")

    # Coalesce repeated paths and identical modules, retaining distinct symbols.
    modules = {}
    canonical = {}
    for path in (control, module, previous):
        if path is not None:
            canonical[path] = modules.setdefault(sha(path), path)
    abis = {p: signatures(p.with_suffix(".notes").read_text(encoding="utf8")) for p in modules.values()}
    groups = []
    for prefix, path, selected in (("", module, args.variants),
                                   ("previous_", previous, args.previous_variants or args.variants)):
        if path is not None:
            canonical_path = canonical[path]
            names = variants(vector(selected, symbol), abis[canonical_path], args.exact)
            groups.append((prefix, canonical_path, names))
    overrides = tiles(args.tile)
    known = {v for _, _, names in groups for v in names}
    if any(k not in known and k+"_full" not in known for k in overrides):
        raise ValueError("tile override does not match selected symbols")
    requested = {control: {PACK: 256}}
    cases = []
    skipped = []
    for tensor, (k, rows) in weights.items():
        for t in tokens:
            plan = arms(control, groups, overrides, k, rows, t)
            if not plan:
                skipped.append(dict(tensor=tensor, t=t, reason="no eligible current kernel"))
                continue
            for arm in plan.values():
                requested.setdefault(arm.module, {})[arm.kernel] = arm.tile[2]
            cases.append((tensor, k, rows, t, plan))
    if not cases:
        raise ValueError("no eligible cases")
    isa = {}
    for path, names in requested.items():
        isa.update(read_isa(path, abis[path], names))
    summary = dict(model=MODEL, asset_catalog_sha256=sha(asset_file), gguf_recorded_sha256=asset["sha256"],
                   gguf_header_sha256=header_sha, gguf_revision=asset["revision"],
                   driver_sha256=sha(Path(__file__)), numpy=np.__version__, seed=args.seed, layer=args.layer,
                   rounds=args.rounds, include_pack=args.include_pack, dry_run=args.dry_run, skipped=skipped,
                   source="independent clipped normal, PCG64, min nonzero magnitude 1/1024",
                   primary="paired median host_us, matrix only, resident weights and prepacked FP16",
                   control=str(control), module=str(module), previous=str(previous) if previous else None,
                   modules={str(path): h for h, path in modules.items()},
                   cases=[dict(tensor=key, k=k, rows=r, t=t,
                               arms={m: dict(kernel=a.kernel, module=str(a.module), tile=a.tile, grid=a.grid(k,r,t))
                                     for m, a in plan.items()}) for key,k,r,t,plan in cases])
    return asset, cases, abis, isa, summary


def raw_table(path):
    # Subsamples are not independent paired rounds. Keep them and warm-ups labelled.
    with path.open(encoding="utf8") as src:
        for line in src:
            data = json.loads(line)
            timing = data.pop("timing", None)
            if not timing:
                continue
            if "times" not in timing:
                yield dict(data, sample=data["phase"], index=0, repeat=1, **timing)
                continue
            yield dict(data, sample="warm", index=0, repeat=1, **timing["warm"])
            for idx, t in enumerate(timing["times"], 1):
                yield dict(data, sample="measured", index=idx, repeat=timing["repeat"], **t)


def run(args):
    asset, cases, abis, isa, plan = prepare(args)
    out = args.out.resolve()
    out.mkdir(parents=True)
    write(out/"isa.csv", list(isa.values()))
    (out/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    print(len(cases), "Q5_K cases,", args.rounds, "rounds,", len(plan["skipped"]), "skipped", flush=True)
    if args.dry_run:
        return
    gguf = reader(args.gguf_py)
    telemetry = Path(load(args.root/"v35.json")["telemetry"])
    control = Path(plan["control"])
    gpu = RoutedDevice(control)
    handles = {}
    results = []
    stop = threading.Event()
    mon = threading.Thread(target=monitor, args=(stop, telemetry, out), daemon=True)
    mon.start()
    try:
        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            launch = bind(gpu, control, abis, handles)
            loaded = None
            for tensor, k, rows, t, variants_for_case in cases:
                if loaded != tensor:
                    fmt, r, width, w, _ = read(asset, tensor, gguf)
                    if (fmt, r, width, w.shape) != ("Q5_K", rows, k, (rows, k//256*176)):
                        raise ValueError("wrong GGUF storage "+tensor)
                    loaded, weight_sha = tensor, digest(w)
                x = activation(args.seed, args.layer, k, rows, t)
                info = dict(tensor=tensor, model=MODEL, fmt=fmt, t=t, k=k, rows=rows,
                            input_sha256=digest(x), weight_sha256=weight_sha)
                try:
                    data = measure(gpu, launch, control, variants_for_case, isa, trace, info, w, x,
                                   args.rounds, args.include_pack)
                except Exception as exc:
                    emit(trace, **info, phase="case_failed", error=str(exc))
                    raise
                results.extend(data)
                print(tensor, t, [(r["mode"], round(r["vs_fp"], 4))
                                  for r in data if r["stage"] == "matrix"], flush=True)
    finally:
        stop.set()
        mon.join(5)
        try:
            write(out/"summary.csv", results)
            if (out/"runs.jsonl").is_file():
                write(out/"raw.csv", list(raw_table(out/"runs.jsonl")))
        finally:
            try:
                for path, handle in handles.items():
                    if path != control:
                        gpu.call("hipModuleUnload", handle)
            finally:
                gpu.close()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--module", type=Path, required=True, help="current .co or .hsaco with .notes and .isa siblings")
    p.add_argument("--control", type=Path, help="stock p16_* code object, defaults to --module")
    p.add_argument("--out", required=True, type=Path, help="new directory")
    p.add_argument("--variants", default="pair,fold", help="comma-separated q5x names; prefix optional")
    p.add_argument("--previous", type=Path, help="also replay an older q5x build in the same rounds")
    p.add_argument("--previous-variants", help="old q5x names, defaults to --variants")
    p.add_argument("--exact", action="store_true", help="do not add matching _full variants")
    p.add_argument("--tile", action="append", default=[], metavar="NAME:ROWS:TOKENS:THREADS")
    p.add_argument("--tokens", "--t", "--T", default="473,1435,2060,4096,8192")
    p.add_argument("--projections", "--tensors", default=",".join(SHAPES))
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--seed", type=int, default=107291)
    p.add_argument("--gguf-py", type=Path, default=Path("F:/AI/llama.cpp/gguf-py"))
    p.add_argument("--include-pack", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="metadata and geometry only, no GPU access")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--rounds", type=int, default=6)
    g.add_argument("--screen", action="store_const", dest="rounds", const=1)
    a = p.parse_args(argv)
    if a.rounds < 1 or (a.rounds > 1 and a.rounds % 2):
        p.error("use --screen or a positive even number of paired rounds")
    return a


if __name__ == "__main__":
    run(arguments())
