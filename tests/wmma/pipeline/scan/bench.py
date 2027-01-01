"""Qwen4 GDN L0 replay. Run from the repository root with an isolated HIP module.

Synthetic FP32 inputs, production layouts and fixed launch geometry. Each timed
arm resets the ring, QKV or recurrent state outside the event interval. One
measurement is one launch. Preparatory and verification launches are never
pooled with the six independent, alternating pairs per candidate and shape.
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
from statistics import median, pstdev
import sys
import threading
import time

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench import metadata
from device import Device, I, N, P, U
from replay import load, monitor, save, sha
from report import write
from routed import signatures


BASE = {"conv": "conv_tile_unit", "scan": "gdn_w12_scan_packed"}
PREFIX = {"conv": "convx_", "scan": "gdnx_"}
GEOMETRY = {"conv": (64, 1024), "scan": (32, 256)}
PROBES = {
    "conv": [(1, 8), (2, 4), (3, 2), (31, 5), (32, 0), (33, 2), (100, 5), (137, 131071)],
    "scan": [(16, 0), (17, 5), (31, 17), (32, 1), (137, 131071), (512, 7)],
}
LONG = ct.c_int64
PTR, WORD, WIDE = (8, "global_buffer"), (4, "by_value"), (8, "by_value")
ABI = {"conv": [PTR]*3+[WORD]*2, "scan": [PTR]*8+[WIDE]}
DEPENDENCIES = {
    "conv": [PTR]*3+[WORD]*2+[PTR, WORD]+[PTR]*8,
    "unit_heads": [PTR],
    "conv_tile_unit": ABI["conv"],
    "scan_factors": [PTR]*5,
    "gdn_w12_prep_kernel": [PTR]*4+[WIDE],
    "gdn_w12_scan_kernel": ABI["scan"],
    "p16_pack": [PTR]*2+[WORD]*3,
}


def digest(a):
    return hashlib.sha256(a).hexdigest()


@dataclass(frozen=True)
class Case:
    op: str
    t: int
    pos: int
    probe: bool = False

    def __post_init__(self):
        if self.op not in BASE or not 1 <= self.t <= 8192 or not 0 <= self.pos <= 262144-self.t:
            raise ValueError(f"unsupported case {self}")
        if self.op == "scan" and self.t < 16:
            raise ValueError("packed scan requires at least 16 rows")

    @property
    def name(self):
        return f"{self.op}-{self.t}-{self.pos}"


def cases(ops, spec):
    requested = []
    for item in spec.split(","):
        n, _, pos = item.partition(":")
        requested.extend(Case(op, int(n), int(pos or 0)) for op in ops)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError("select distinct T[:pos] cases")
    probes = [Case(op, t, p, True) for op in ops for t, p in PROBES[op]
              if Case(op, t, p) not in requested]
    return probes + requested


def select(ops, requested):
    if not requested:
        return {k: None for k in ops}
    selected = {}
    for name in requested.split(","):
        names = [op for op in ops if name.startswith(PREFIX[op])]
        if not names and len(ops) == 1:
            names = list(ops)
            name = PREFIX[names[0]] + name
        if len(names) != 1 or not re.fullmatch(r"\w+", name):
            raise ValueError("use gdnx_* and convx_* names for --ops both")
        group = selected.setdefault(names[0], [])
        if name in group:
            raise ValueError(f"repeated variant {name}")
        group.append(name)
    return selected


def inspect(path, selection, reference=False):
    notes, assembly = path.with_suffix(".notes"), path.with_suffix(".isa")
    text = notes.read_text()
    if not re.search(r"(?m)^amdhsa.target:.*gfx1201\b", text):
        raise ValueError("expected gfx1201 code object notes")
    abi, meta = signatures(text), metadata(text)
    code = assembly.read_text() if assembly.exists() else ""
    source = dict(module=str(path.resolve()), module_sha256=sha(path), notes_sha256=sha(notes),
                  isa_sha256=sha(assembly) if code else None)
    records = {}
    for op, requested in selection.items():
        names = [] if reference else requested or sorted(n for n in abi if n.startswith(PREFIX[op]))
        if not names and not reference:
            raise ValueError(f"no {op} variants in {path}")
        for name in [BASE[op], *names]:
            m = meta.get(name, {})
            if (abi.get(name) != ABI[op] or m.get("wavefront_size") != 32
                    or m.get("max_flat_workgroup_size", 0) < GEOMETRY[op][1]):
                raise ValueError(f"invalid {name} ABI or launch bounds in {path}")
            row = dict(source, op=op, kernel=name, wave=32, vgpr=m["vgpr_count"], sgpr=m["sgpr_count"],
                       lds=m["group_segment_fixed_size"], private=m["private_segment_fixed_size"],
                       spills=m["sgpr_spill_count"] + m["vgpr_spill_count"])
            if code:
                label = "<"+name+">:"
                if label not in code:
                    raise ValueError(f"missing {name} in {assembly}")
                body = code.split(label, 1)[1].split("\n\n", 1)[0]
                for key in ("v_wmma_f32_16x16x16_f16", "v_exp", "v_rsq", "ds_bpermute", "ds_load",
                            "ds_store", "scratch_load", "scratch_store"):
                    row[key] = body.count(key)
                if op == "scan" and row["v_wmma_f32_16x16x16_f16"] != 26:
                    raise ValueError(f"unexpected packed-scan WMMA count in {name}")
            if row["private"] or row["spills"] or row.get("scratch_load") or row.get("scratch_store"):
                raise ValueError(f"spill or private memory in {name}")
            records[name] = row
    return abi, records


def modules(path, ref_path, selection):
    abi, local = inspect(path, selection)
    ref_abi, old = (inspect(ref_path, selection, True) if ref_path else (abi, local))
    required = set()
    if "conv" in selection:
        required.update(["conv", "unit_heads"])
    if "scan" in selection:
        required.update(set(DEPENDENCIES)-{"conv", "unit_heads"})
    for name in required:
        if ref_abi.get(name) != DEPENDENCIES[name]:
            raise ValueError(f"missing or incompatible reference dependency {name}")
    records = {}
    for op in selection:
        base = BASE[op]
        rows = {"control": old[base]}
        if local[base]["module_sha256"] != old[base]["module_sha256"]:
            rows["linked"] = local[base]
        rows.update({k: v for k, v in local.items() if k.startswith(PREFIX[op])})
        records[op] = rows
    return records, abi, ref_abi


class Trial(Device):
    """Match the signed 64-bit T in both GDN kernels without truncating it to U32."""
    def __init__(self, path, ref_path, abi, ref_abi):
        super().__init__(path)
        self.abi, self.ref_abi = abi, ref_abi
        self.external = P()
        if ref_path and path.resolve() != ref_path.resolve():
            self.call("hipModuleLoad", ct.byref(self.external), os.fsencode(ref_path))

    def bind(self, name, grid, threads, *params, control=False):
        abi = self.ref_abi if control else self.abi
        given = [(ct.sizeof(x), "global_buffer" if isinstance(x, P) else "by_value") for x in params]
        if abi.get(name) != given:
            raise ValueError(f"launch ABI {name} {given} vs {abi.get(name)}")
        fn, blocks = P(), I()
        module = self.external if control and self.external else self.module
        self.call("hipModuleGetFunction", ct.byref(fn), module, name.encode())
        self.call("hipModuleOccupancyMaxActiveBlocksPerMultiprocessor", ct.byref(blocks), fn, threads, N(0))
        raw = (P * len(params))(*(ct.addressof(x) for x in params))

        def launch():
            if len(params) != len(raw):  # Retain ctypes argument storage.
                raise ValueError("bad parameter list")
            self.call("hipModuleLaunchKernel", fn, *grid, 1, threads, 1, 1, 0, self.stream, raw, P())

        launch.blocks_per_cu = blocks.value
        return launch

    def copy(self, dst, src, size):
        self.call("hipMemcpyAsync", dst, src, N(size), 3, self.stream)

    def poison(self, dst, size):
        # All-ones is NaN in both FP16 and FP32. Finite checks flag skipped stores.
        self.call("hipMemsetAsync", dst, 0xff, N(size), self.stream)

    def close(self):
        try:
            if self.external:
                self.call("hipModuleUnload", self.external)
        finally:
            super().close()

def inputs(case, seed):
    """Each case uses a stable seed irrespective of filtering or trial order."""
    t = case.t
    rng = np.random.default_rng([seed, t, case.pos])

    def sample(shape, scale):
        a = rng.standard_normal(shape, dtype=np.float32)
        a *= np.float32(scale)
        return a

    x = sample((t, 12288), .25)
    coeff = sample((8192, 4), .4)
    ring = sample((3, 8192), .25)
    if not case.pos:
        ring.fill(0)
    # The serial +0 accumulator determines the sign of this exact zero.
    x[0, 0] = 0
    ring[:, 0] = 0
    coeff[0, :] = -1
    if case.probe:
        # A zero head stresses normalization near epsilon. Adjacent columns
        # and the next token still carry distinct values.
        x[0, 128:256] = 0
        ring[:, 128:256] = 0
        x[-1, -1] = -0.
    data = dict(qkv=x, coeff=coeff, ring=ring)
    if case.op == "scan":
        state = sample((32, 128, 128), .06)
        if not case.pos:
            state.fill(0)
        data.update(state=state, gamma=sample(128, .16)+np.float32(1),
                    ba=sample((t, 64), .9), bias=sample(32, .8)-np.float32(1),
                    a=rng.uniform(-.7, -.02, 32).astype(np.float32))
    return data


def ring_after(data, pos):
    ring = data["ring"].copy()
    rows = data["qkv"]
    for t in range(max(0, len(rows)-3), len(rows)):
        ring[(pos+t) % 3] = rows[t, :8192]
    return ring


def compare(name, result, expected=None):
    kind = np.uint16 if result.dtype == np.float16 else np.uint32
    bits = result.view(kind)
    bad = int(result.size - np.count_nonzero(np.isfinite(result)))
    info = dict(sha256=digest(result), checked=int(bits.size), nonfinite=bad, different=0)
    if expected is not None:
        if expected.shape != result.shape or expected.dtype != result.dtype:
            raise ValueError("reference shape or dtype mismatch")
        other = expected.view(kind)
        diff = bits != other
        info["different"] = int(np.count_nonzero(diff))
        if info["different"]:
            idx = tuple(int(i) for i in np.unravel_index(diff.argmax(), diff.shape))
            info.update(first=str(idx), actual=hex(int(bits[idx])), expected=hex(int(other[idx])))
    return {name+"_"+k: v for k, v in info.items()}


def prepare(gpu, case, data):
    """Build all mutable buffers, immutable snapshots and reference operations."""
    t, pos = case.t, case.pos
    d = {k: gpu.upload(v) for k, v in data.items()}
    frozen = {k: (d[k], v.shape, v.dtype, digest(v)) for k, v in data.items()}
    # Retain the fused 12288 stride, including the 4096 channels of Z.
    x, ring = gpu.buf(data["qkv"].nbytes), gpu.buf(data["ring"].nbytes)
    conv = (x, d["coeff"], ring, U(pos), U(t))

    def reset_conv():
        gpu.copy(x, d["qkv"], data["qkv"].nbytes)
        gpu.copy(ring, d["ring"], data["ring"].nbytes)

    if case.op == "conv":
        serial = gpu.bind("conv", (32, 1), 256, x, d["coeff"], ring, U(pos), U(1), P(), U(t),
                          *[P() for _ in range(8)], control=True)
        unit = gpu.bind("unit_heads", (32, t), 128, x, control=True)

        def read_conv():
            return gpu.download(x, (t, 12288)), gpu.download(ring, (3, 8192))

        return conv, reset_conv, read_conv, (serial, unit), frozen

    chunks = (t+15)//16
    gate, beta = gpu.buf(t*32*4), gpu.buf(t*32*4)
    tp = gpu.buf(chunks*32*256*4)
    state, raw, out = gpu.buf(data["state"].nbytes), gpu.buf(t*4096*4), gpu.buf(t*4096*2)
    reset_conv()
    gpu.bind(BASE["conv"], (64, 1), 1024, *conv, control=True)()
    gpu.bind("scan_factors", (t, 1), 32, d["ba"], d["a"], d["bias"], gate, beta, control=True)()
    gpu.bind("gdn_w12_prep_kernel", (16, chunks), 64, x, gate, beta, tp, LONG(t), control=True)()
    gpu.check()
    for name, ptr, shape, dtype in (("prepared_qkv", x, (t, 12288), np.float32),
                                    ("gate", gate, (t, 32), np.float32),
                                    ("beta", beta, (t, 32), np.float32),
                                    ("tp", tp, (chunks, 32, 512), np.float16)):
        value = gpu.download(ptr, shape, dtype)
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite {name} from reference preparation")
        frozen[name] = ptr, shape, dtype, digest(value)
    common = (state, x, gate, beta, P(x.value + 8192*4), d["gamma"], tp)
    unpacked = gpu.bind("gdn_w12_scan_kernel", (32, 1), 256, *common, raw, LONG(t), control=True)
    # p16_pack writes 2048 elements per workgroup, two groups per 4096-wide row.
    pack = gpu.bind("p16_pack", (2*t, 1), 256, raw, out, U(4096), U(4096), U(t), control=True)

    def reset_scan():
        gpu.copy(state, d["state"], data["state"].nbytes)
        gpu.poison(out, t*4096*2)

    def read_scan():
        return gpu.download(out, (256, t, 16), np.float16), gpu.download(state, (32, 128, 128))

    gpu.poison(raw, t*4096*4)
    return (*common, out, LONG(t)), reset_scan, read_scan, (unpacked, pack), frozen


def schedule(names, rounds):
    for i in range(rounds):
        offset = (i//2) % len(names)
        order = names[offset:]+names[:offset]
        for name in (order[::-1] if i % 2 else order):
            yield i+1, name, "BA" if i % 2 else "AB"


def summarize(pairs, rounds):
    result = []
    for name in dict.fromkeys(r["variant"] for r in pairs):
        group = [r for r in pairs if r["variant"] == name]
        if [(r["pair"], r["order"]) for r in group] != [
                (i+1, "BA" if i % 2 else "AB") for i in range(rounds)]:
            raise ValueError(f"invalid pair schedule for {name}")
        row = dict(group[0], n=rounds, screen=rounds == 1)
        for key in ("pair", "order"):
            del row[key]
        for k in ("a_us", "b_us", "a_host_us", "b_host_us", "delta_us", "speedup", "speedup_pct"):
            values = [x[k] for x in group]
            row[k] = median(values)
            row[k+"_min"], row[k+"_max"] = min(values), max(values)
            row[k+"_sd"] = pstdev(values) if rounds > 1 else None
        for order in ("AB", "BA"):
            values = [x["speedup_pct"] for x in group if x["order"] == order]
            row[order+"_pct"] = median(values) if values else None
        result.append(row)
    return result


def run_case(gpu, case, records, seed, rounds, failed, pairs, record):
    data = inputs(case, seed)
    params, reset, read, oracle, frozen = prepare(gpu, case, data)
    grid, threads = GEOMETRY[case.op]
    jobs = {label: gpu.bind(row["kernel"], (grid, 1), threads, *params, control=label == "control")
            for label, row in records.items()}
    hashes = {k: v[3] for k, v in frozen.items()}
    info = dict(case=case.name, **vars(case), grid_x=grid, threads=threads,
                input_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest())
    record(dict(info, phase="inputs", **{k+"_sha256": v for k, v in hashes.items()}))
    reset()
    for call in oracle:
        call()
    gpu.check()
    expected = read()
    oracle_row = dict(info, phase="oracle", guards=True,
                      **compare("output", expected[0]), **compare("state", expected[1]))
    if case.op == "conv":
        # Compare untouched Z and all three raw ring rows to independent host data.
        oracle_row.update(compare("z", np.ascontiguousarray(expected[0][:, 8192:]),
                                  np.ascontiguousarray(data["qkv"][:, 8192:])))
        oracle_row.update(compare("state", expected[1], ring_after(data, case.pos)))
        oracle_row["zero_sign"] = int(expected[0][0, 0].view(np.uint32))
    oracle_row["ok"] = not any(value for key, value in oracle_row.items()
                               if key.endswith(("_nonfinite", "_different", "zero_sign")))
    record(oracle_row)
    if not oracle_row["ok"]:
        raise ValueError(f"invalid reference output for {case.name}")

    def run(label, phase, **trial):
        row = dict(info, phase=phase, variant=label, kernel=records[label]["kernel"],
                   module_sha256=records[label]["module_sha256"],
                   blocks_per_cu=jobs[label].blocks_per_cu, **trial)
        try:
            reset()
            # Device.elapsed synchronizes our stream before recording the event.
            row["start_unix"] = time.time()
            row.update(gpu.elapsed([jobs[label]]), end_unix=time.time())
            gpu.check()
            row["guards"] = True
            if phase == "check":
                y, state = read()
                row.update(compare("output", y, expected[0]), **compare("state", state, expected[1]))
                row["ok"] = not any(row[k] for k in (
                    "output_different", "state_different", "output_nonfinite", "state_nonfinite"))
            if phase == "time" and (row["event_us"] <= 0 or not math.isfinite(row["event_us"])):
                raise ValueError(f"invalid timing for {case.name}")
        except Exception as exc:
            record(dict(row, error=str(exc), ok=False))
            raise
        record(row)
        return row

    for label in jobs:
        row = run(label, "check")
        if not row["ok"]:
            if label == "control":
                raise ValueError(f"control differs from independent reference for {case.name}")
            failed.add((case.op, label))
    del expected
    names = [k for k in jobs if k != "control" and (case.op, k) not in failed]
    if rounds and names and not case.probe:
        for label in ("control", *names):
            run(label, "warmup")
        for pair, name, order in schedule(names, rounds):
            timed = {}
            for i, arm in enumerate(order):
                label = "control" if arm == "A" else name
                timed[arm] = run(label, "time", pair=pair, order=order, arm=arm, position=i, opponent=name)
            a, b = timed["A"], timed["B"]
            ratio = a["event_us"] / b["event_us"]
            pairs.append(dict(info, variant=name, pair=pair, order=order, control_sha256=a["module_sha256"],
                              module_sha256=b["module_sha256"], a_us=a["event_us"], b_us=b["event_us"],
                              a_host_us=a["host_us"], b_host_us=b["host_us"], speedup=ratio,
                              delta_us=b["event_us"]-a["event_us"], speedup_pct=100*(ratio-1)))
    for name, (ptr, shape, dtype, expected_hash) in frozen.items():
        if digest(gpu.download(ptr, shape, dtype)) != expected_hash:
            raise ValueError(f"read-only input {name} changed during {case.name}")
    record(dict(info, phase="readonly", ok=True))
    gpu.clear()

def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="experiment folder with optional v35.json telemetry path")
    p.add_argument("--module", required=True, type=Path, help="code object with .notes and .isa siblings")
    p.add_argument("--ref-module", "--control-module", "--control", type=Path)
    p.add_argument("--out", type=Path, required=True, help="new or empty output directory")
    p.add_argument("--ops", choices=["both", *BASE], default="both")
    p.add_argument("--cases", "--tokens", "--t", default="473,1435,2060,4096:4096,8192:65536",
                   help="comma-separated T[:pos], in addition to always-on boundary checks")
    p.add_argument("--variants", help="comma-separated kernel names, defaults to all matching names")
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--telemetry", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="verify geometry and module metadata on CPU")
    g.add_argument("--checks-only", action="store_true", help="validation without speed measurements")
    g.add_argument("--screen", action="store_true", help="one exploratory pair per shape and candidate")
    args = p.parse_args(argv)
    if args.seed < 0:
        p.error("seed must be nonnegative")
    return args


def main(argv=None):
    args = arguments(argv)
    selection = select(list(BASE) if args.ops == "both" else [args.ops], args.variants)
    plan = cases(selection, args.cases)
    rounds = 0 if args.checks_only or args.dry_run else 1 if args.screen else 6
    records, abi, ref_abi = modules(args.module, args.ref_module, selection)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"use a new output directory {out}")
    write(out/"isa.csv", [dict(variant=k, **row) for rows in records.values() for k, row in rows.items()])
    telemetry = args.telemetry
    if not telemetry and (args.root/"v35.json").is_file():
        path = load(args.root/"v35.json").get("telemetry")
        telemetry = Path(path) if path else None
    manifest = dict(driver_sha256=sha(Path(__file__)), argv=sys.argv if argv is None else list(map(str, argv)),
                    python=sys.version, numpy=np.__version__, rocm=os.environ.get("ROCM_PATH"),
                    seed=args.seed, pairs=rounds, cases=[vars(c) for c in plan], kernels=records,
                    primary="HIP event_us per launch, median of per-pair speedup A/B, delta_us B minus A",
                    policy="no timed samples for failed variants, preserve all pair observations",
                    reset="device copy of original state or QKV and ring before each launch, outside events",
                    scope="L0 synthetic inputs, kernel only, no prefill throughput or quality claim",
                    telemetry=str(telemetry) if telemetry else None, dry_run=args.dry_run, start_unix=time.time())
    save(out/"manifest.json", manifest)
    if args.dry_run:
        print("CPU geometry/ABI checks only", len(plan), "cases", list(records))
        return
    rows, pairs, summary, failed = [], [], [], set()
    stop, worker, gpu = threading.Event(), None, None
    try:
        gpu = Trial(args.module, args.ref_module, abi, ref_abi)
        manifest["device"] = gpu.name
        if telemetry:
            worker = threading.Thread(target=monitor, args=(stop, telemetry, out), daemon=True)
            worker.start()
        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            def record(row):
                print(json.dumps(row, allow_nan=False), file=trace, flush=True)
                rows.append(row)

            for case in plan:
                start = len(pairs)
                try:
                    run_case(gpu, case, records[case.op], args.seed, rounds, failed, pairs, record)
                except Exception as exc:
                    record(dict(case=case.name, phase="case_failed", error=str(exc)))
                    raise
                results = summarize(pairs[start:], rounds)
                summary.extend(results)
                print(case.name, {x["variant"]: round(x["speedup_pct"], 2) for x in results},
                      "failed", sorted(failed), flush=True)
        if failed:
            raise ValueError(f"bitwise mismatches {sorted(failed)}")
        manifest["complete"] = True
    except Exception as exc:
        manifest.update(complete=False, error=str(exc))
        raise
    finally:
        stop.set()
        if worker:
            worker.join(5)
        manifest.update(end_unix=time.time(), failed=sorted(failed))
        save(out/"manifest.json", manifest)
        for row in summary:
            row["all_checks_ok"] = (row["op"], row["variant"]) not in failed
        write(out/"runs.csv", rows)
        write(out/"checks.csv", [r for r in rows if r["phase"] in ("check", "oracle", "readonly")])
        write(out/"pairs.csv", pairs)
        write(out/"summary.csv", summary)
        if gpu:
            gpu.close()


if __name__ == "__main__":
    main()
