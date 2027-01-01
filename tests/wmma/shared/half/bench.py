"""Isolated Wave32 FP16 activation packing, compared with linked P3 kernels.

Run from the repository root after Build.ps1. No inference profile is changed.
The default runs six AB/BA pairs per candidate and shape. Each interval repeats
the same independent, overwrite-only launch. Repeats are not separate samples.
Compare synchronized host time for all arms. Retain unreliable HIP events as
diagnostics, including negative intervals.
"""
import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

sys.dont_write_bytecode = True
WMMA = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(WMMA), str(WMMA/"pipeline")]
from bench import metadata
from device import N
from gqa_bench import schedule, summarize
from q5_bench import Arm, bind, digest, emit, vector
from replay import load, monitor, save, sha
from report import write
from routed import RoutedDevice, signatures


BASE = {"pack": "p16_pack", "pairs": "p16_pack_pairs", "norm": "p16_norm_pack", "glu": "p16_glu_pack"}
PTR, U32 = (8, "global_buffer"), (4, "by_value")
DEFAULTS = {
    # K=2048 and 4096 are shared across different model paths.
    "pack": [(473, 2048), (2060, 2048), (4096, 2048), (8192, 2048),
             (4096, 256, 260), (4096, 4096), (1024, 4096),
             (2052, 3072), (8192, 3072), (8192, 1536), (8192, 768), (8192, 4096)],
    "pairs": [(473, 2048), (2060, 2048), (4096, 2048), (8192, 2048)],
    "norm": [(128, 6656), (1024, 6656), (1024, 2048), (2052, 3072)],
    "glu": [(256, 19968), (1024, 19968)],
}
EDGES = [(1, 256, 260), (3, 512), (15, 768, 772), (16, 256), (17, 2048, 2052),
         (127, 3072), (129, 6656, 6660), (255, 4096)]
NORM_EDGES = [(1, 256), (3, 2048), (17, 3072), (127, 6656), (129, 4096)]
GLU_EDGES = [(1, 256), (3, 512), (15, 768), (16, 3072), (17, 19968), (127, 19968), (129, 4096)]


@dataclass(frozen=True)
class Case:
    op: str
    t: int
    k: int
    pitch: int = 0
    probe: bool = False

    def __post_init__(self):
        if not self.pitch:
            object.__setattr__(self, "pitch", self.k)
        if (self.op not in BASE or not 1 <= self.t <= 8192 or not 256 <= self.k <= 32768
                or self.k % 256 or self.pitch % 4 or not self.k <= self.pitch <= 65536
                or (self.op in ("norm", "glu") and self.pitch != self.k)):
            raise ValueError(f"invalid HALF geometry {self}")

    @property
    def name(self):
        return f"{self.op}-{self.t}-{self.k}-{self.pitch}"

    @property
    def grid(self):
        return (self.t if self.op == "norm" else (self.t*self.k+2047)//2048, 1)

    @property
    def span(self):
        return 64 if self.op == "pairs" else 16


def plan(ops, requested=None):
    timed, probes = [], []
    for op in ops:
        specs = [tuple(map(int, v.split(":"))) for v in vector(requested)] if requested else DEFAULTS[op]
        if any(len(v) not in (2, 3) for v in specs):
            raise ValueError("use T:K[:pitch] shapes")
        timed.extend(Case(op, *s) for s in specs)
        for edge in {"norm": NORM_EDGES, "glu": GLU_EDGES}.get(op, EDGES):
            if Case(op, *edge) not in timed:
                probes.append(Case(op, *edge, probe=True))
    if len(set(timed)) != len(timed):
        raise ValueError("duplicate timing case")
    return probes + timed


def data(case, seed):
    rng = np.random.default_rng([seed, case.t, case.k, case.pitch])
    # Allocate exactly the active tail of the last row, with no unused pitch.
    x = rng.standard_normal((case.t-1)*case.pitch+case.k, dtype=np.float32)
    rows = np.ndarray((case.t, case.k), dtype=np.float32, buffer=x, strides=(case.pitch*4, 4))
    if case.pitch != case.k and case.t > 1:
        x[:-case.k].reshape(-1, case.pitch)[:, case.k:] = np.nan
    gain = rng.standard_normal(case.k, dtype=np.float32) * np.float32(.25) + np.float32(1.)
    if case.probe:
        # Signed zero, half subnormals, exact rounding ties and the finite limit.
        rows[0, :10] = [0., -0., 2**-21, 2**-20, -(2**-20), 2**-10,
                        16.+2**-7, 16.+3*2**-7, 65504*16., -65504*16.]
        if case.op == "norm" and case.t > 1:
            rows[1] = 0.
            rows[1, ::2] = -0.
    return x, rows, gain


def normalized(x, gain, eps, bias):
    # Squaring an FP32 value is exact in FP64. Add each column to the same
    # lane as the GPU and reproduce both XOR trees in descending order.
    n, k = x.shape
    partial = np.zeros((n, 256), dtype=np.float64)
    for j in range(0, k, 256):
        a = x[:, j:j+256].astype(np.float64)
        partial += a*a
    sums = partial.reshape(n, 8, 32)
    for dist in (16, 8, 4, 2, 1):
        sums = sums[..., :dist] + sums[..., dist:]
    sums = sums[..., 0]
    for dist in (4, 2, 1):
        sums = sums[:, :dist] + sums[:, dist:]
    variance = sums.astype(np.float32)/np.float32(k) + eps
    inv = np.float32(1.)/np.sqrt(variance.astype(np.float64)).astype(np.float32)
    return (x*inv) * (gain+bias)


def reference(case, x, gain, eps, bias):
    result = np.empty((case.k//case.span, case.t, case.span), dtype=np.uint16)
    for start in range(0, case.t, 256):
        rows = x[start:start+256]
        if case.op == "norm":
            rows = normalized(rows, gain, eps, bias)
        bits = (rows*np.float32(1/16)).astype("<f2").view("<u2")
        result[:, start:start+len(rows)] = bits.reshape(len(rows), -1, case.span).transpose(1, 0, 2)
    return result


def modules(module, alt, ops, requested):
    paths, abis, isa = {}, {}, {}
    for op in ops:
        paths[op] = alt or module.with_name("quants.hsaco" if op in ("norm", "glu") else "kernels.hsaco")
    jobs = {op: {} for op in ops}
    for path in dict.fromkeys([module, *paths.values()]):
        notes, obj = path.with_suffix(".notes"), path.with_suffix(".isa")
        text, code = notes.read_text(encoding="utf-8-sig"), obj.read_text(encoding="utf-8-sig")
        if not any("gfx1201" in s for s in text.splitlines() if s.startswith("amdhsa.target:")):
            raise ValueError(f"expected gfx1201 {path}")
        abi, meta = signatures(text), metadata(text)
        abis[path] = abi
        hashes = dict(module=str(path), module_sha256=sha(path), notes_sha256=sha(notes), isa_sha256=sha(obj))
        for op in ops:
            names = []
            if path == module:
                prefix = "p16x_"+op+"_"
                variants = ([prefix + n.removeprefix(prefix) for n in vector(requested)] if requested
                            else sorted(n for n in abi if n.startswith(prefix)))
                if not variants:
                    raise ValueError(f"no variants for {op}")
                names.extend(variants)
            if path == paths[op]:
                names.append(BASE[op])
            for name in names:
                expected = {"norm": [PTR]*3+[U32]*4, "glu": [PTR]*3+[U32]*3}.get(op, [PTR]*2+[U32]*3)
                marker, m = "<"+name+">:", meta.get(name, {})
                if (abi.get(name) != expected or code.count(marker) != 1
                        or m.get("wavefront_size") != 32 or m.get("max_flat_workgroup_size", 0) < 256):
                    raise ValueError(f"review {name} ABI or geometry in {path}")
                body = code.split(marker, 1)[1].split("\n\n", 1)[0]
                stats = dict(hashes, op=op, kernel=name, vgpr=m["vgpr_count"], sgpr=m["sgpr_count"],
                             lds=m["group_segment_fixed_size"], private=m["private_segment_fixed_size"],
                             spills=m["vgpr_spill_count"] + m["sgpr_spill_count"])
                for key in ("global_load", "global_store", "TH_LOAD_NT", "TH_STORE_NT", "ds_bpermute",
                            "s_barrier_signal", "scratch_load", "scratch_store"):
                    stats[key] = body.count(key)
                if any(stats[key] for key in ("spills", "private", "scratch_load", "scratch_store")):
                    raise ValueError(f"unexpected scratch use in {name}")
                if op != "norm" and (stats["lds"] or stats["s_barrier_signal"]):
                    raise ValueError(f"unexpected group synchronization in {name}")
                isa[name] = stats
                jobs[op][name] = Arm(path, name, (1, 1, 256))
    return jobs, isa, abis


def timing(raw):
    event, host = raw["event_us"], raw["host_us"]
    if not math.isfinite(host) or host <= 0:
        raise ValueError(f"invalid synchronized host time {raw}")
    result = dict(raw, event_valid=math.isfinite(event) and 0 < event <= host)
    if not math.isfinite(event):
        result.update(event_raw=str(event), event_us=None)
    return result


def glu_up(case, rows, seed):
    up = np.random.default_rng([seed, case.t, case.k, 1]).standard_normal(rows.size, dtype=np.float32)
    rows[0, :6] = [0., -0., 12., -12., 90., -90.]
    # data() sets ten boundary values, including 65504 * 16. Multiplying
    # that gate by an unbounded random up value would overflow the control.
    up[:10] = 1.
    return up


def run_case(gpu, launch, case, arms, isa, args, failed, record, pairs):
    flat, rows, gain = data(case, args.seed)
    eps = np.float32(1e-6)
    bias = np.float32(1. if case.probe else 0.)
    if case.op == "glu":
        # Muse uses SwiGLU. Exercise the GELU branch in separate correctness
        # probes. P3 is the bitwise oracle for HIP expf and tanhf.
        gelu = int(case.probe and case.t in (1, 16, 127))
        up = glu_up(case, rows, args.seed)
        expected = np.empty((case.k//16, case.t, 16), dtype=np.uint16)
    else:
        expected = reference(case, rows, gain, eps, bias)
    src, dst = gpu.upload(flat), gpu.buf(expected.nbytes)
    readonly = [(src, flat)]
    if case.op == "norm":
        g = gpu.upload(gain)
        readonly.append((g, gain))
        params = (src, g, dst, case.k, case.t, int(eps.view("u4")), int(bias.view("u4")))
    elif case.op == "glu":
        u = gpu.upload(up)
        readonly.append((u, up))
        params = (src, u, dst, case.k, case.t, gelu)
    else:
        params = (src, dst, case.pitch, case.k, case.t)
    jobs = {name: launch(arm, case.grid, *params) for name, arm in arms.items()}
    base = BASE[case.op]
    tags = dict(case=case.name, **vars(case), span=case.span, grid=case.grid[0], threads=256,
                input_sha256=digest(flat), reference_sha256=None if case.op == "glu" else digest(expected),
                payload_bytes=case.t*case.k*(10 if case.op == "glu" else 6))
    if case.op == "norm":
        tags.update(gain_sha256=digest(gain), eps=float(eps), bias=float(bias))
    if case.op == "glu":
        tags.update(up_sha256=digest(up), gelu=gelu, oracle="P3 output and signed-zero sentinels")
    ref = None

    def sample(name, phase, repeat=1, **trial):
        row = dict(tags, kernel=name, phase=phase, start_unix=time.time(),
                   blocks_per_cu=jobs[name].blocks_per_cu, module_sha256=isa[name]["module_sha256"],
                   repeat=repeat, **trial)
        try:
            if phase == "check":
                gpu.call("hipMemset", dst, 255, N(expected.nbytes))
            row.update(timing(gpu.elapsed([jobs[name]], repeat)), end_unix=time.time())
            if phase == "check":
                gpu.check()
                result = gpu.download(dst, expected.shape, np.uint16)
                if case.op == "glu" and name == base:
                    if result[0, 0, :2].tolist() != [0, 0x8000]:
                        raise ValueError("P3 changed the GLU signed-zero sentinels")
                    expected[:] = result
                    tags["reference_sha256"] = row["reference_sha256"] = digest(result)
                diff = result != expected
                row.update(checked=result.size, different=int(np.count_nonzero(diff)), guards=True,
                           nonfinite=int(result.size-np.count_nonzero(np.isfinite(result.view("<f2")))),
                           output_sha256=digest(result))
                if ref is not None:
                    row["vs_p3"] = int(np.count_nonzero(result != ref))
                if row["different"]:
                    at = tuple(int(v) for v in np.unravel_index(diff.argmax(), diff.shape))
                    row.update(first=str(at), got=hex(int(result[at])), expected=hex(int(expected[at])))
                row["ok"] = not (row["different"] or row.get("vs_p3") or row["nonfinite"])
                record(row)
                return row, result
            record(row)
            return row
        except Exception as exc:
            record(dict(row, ok=False, error=str(exc)))
            raise

    row, ref = sample(base, "check")
    if not row["ok"]:
        raise ValueError(f"reference failed finiteness or independent checks for {case.name} {row}")
    for name in jobs:
        if name == base:
            continue
        check, _ = sample(name, "check")
        if not check["ok"]:
            failed.add(name)
    names = [k for k in jobs if k != base and k not in failed]
    if not case.probe and args.rounds and names:
        for name in [base, *names]:
            sample(name, "warm", args.repeat)
        for pair, name, order in schedule(names, args.rounds):
            timed = {}
            for side in order:
                timed[side] = sample(base if side == "A" else name, "time", args.repeat,
                                     pair=pair, order=order, side=side, variant=name)
            a, b = timed["A"], timed["B"]
            ratio = a["host_us"]/b["host_us"]
            pairs.append(dict(tags, variant=name, pair=pair, order=order, repeat=args.repeat,
                              control_sha256=a["module_sha256"], module_sha256=b["module_sha256"],
                              timer="host_us", a_us=a["host_us"], b_us=b["host_us"], a_host_us=a["host_us"],
                              b_host_us=b["host_us"], speedup=ratio, speedup_pct=100*(ratio-1),
                              delta_us=b["host_us"]-a["host_us"]))
    gpu.check()
    for ptr, source in readonly:
        if digest(gpu.download(ptr, source.shape, source.dtype)) != digest(source):
            raise ValueError(f"changed read-only input for {case.name}")
    record(dict(tags, phase="postcheck", readonly=True, guards=True))
    gpu.clear()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--module", type=Path, required=True, help="half.hsaco from Build.ps1")
    p.add_argument("--ref-module", type=Path, help="override stock object for the selected operation")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ops", default="pack,pairs,norm", help="comma-separated pack,pairs,norm,glu")
    p.add_argument("--variants", help="comma-separated suffixes for the selected operation")
    p.add_argument("--cases", help="comma-separated T:K[:pitch] override, plus automatic tail probes")
    p.add_argument("--seed", type=int, default=120130)
    p.add_argument("--repeat", type=int, default=64, help="launches per synchronized interval")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true", help="CPU metadata and geometry only")
    g.add_argument("--checks-only", action="store_const", dest="rounds", const=0)
    g.add_argument("--screen", action="store_const", dest="rounds", const=1)
    g.add_argument("--rounds", type=int)
    p.set_defaults(rounds=6)
    args = p.parse_args(argv)
    if args.repeat < 1 or args.seed < 0 or args.rounds < 0 or (args.rounds > 1 and args.rounds % 2):
        p.error("invalid seed, repeat or number of alternating rounds")
    if set(vector(args.ops)) - set(BASE):
        p.error("unknown operation")
    return args


def main(argv=None):
    args = arguments(argv)
    ops = vector(args.ops)
    cases = plan(ops, args.cases)
    groups, isa, abis = modules(args.module, args.ref_module, ops, args.variants)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    write(out/"isa.csv", list(isa.values()))
    cfg = args.root/"v35.json"
    telemetry = load(cfg).get("telemetry") if cfg.exists() else None
    info = dict(start_unix=time.time(), driver_sha256=sha(Path(__file__)), argv=sys.argv if argv is None else argv,
                python=sys.version, numpy=np.__version__, rocm=os.environ.get("ROCM_PATH"), seed=args.seed,
                rounds=args.rounds, repeat=args.repeat, dry_run=args.dry_run, telemetry=telemetry,
                helpers={s: sha(WMMA/s) for s in ("device.py", "routed.py", "pipeline/q5_bench.py",
                                                 "pipeline/gqa_bench.py", "replay.py")},
                cases=[vars(case) for case in cases], kernels=isa,
                primary="synchronized host microseconds per launch, median of A/B within alternating pairs",
                secondary="HIP event times retained only as diagnostics, valid if finite and 0 < event <= host",
                policy="exclude failed bitwise probes, retain all timed observations regardless of speed",
                scope="synthetic L0, repeated writes, payload counts FP32 input(s) plus FP16 output only")
    save(out/"manifest.json", info)
    if args.dry_run:
        print(len(isa), "symbols", len(cases), "cases, CPU only")
        return
    stop, worker, gpu, handles = threading.Event(), None, None, {}
    runs, pairs, summary, failed = [], [], [], set()
    try:
        gpu = RoutedDevice(args.module)
        info["device"] = gpu.name
        launch = bind(gpu, args.module, abis, handles)
        if telemetry:
            worker = threading.Thread(target=monitor, args=(stop, Path(telemetry), out), daemon=True)
            worker.start()
        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            def record(row):
                emit(trace, **row)
                runs.append(row)

            for case in cases:
                start = len(pairs)
                try:
                    run_case(gpu, launch, case, groups[case.op], isa, args, failed, record, pairs)
                except Exception as exc:
                    record(dict(case=case.name, phase="failed", error=str(exc)))
                    raise
                stats = summarize(pairs[start:], args.rounds)
                for row in stats:
                    for side in ("a", "b"):
                        row[side+"_logical_GBs"] = row["payload_bytes"]/row[side+"_us"]/1e3
                summary.extend(stats)
                print(case.name, {r["variant"]: round(r["speedup_pct"], 2) for r in stats},
                      "failed", sorted(failed), flush=True)
        if failed:
            raise ValueError(f"bitwise comparison failed for {sorted(failed)}")
        info["complete"] = True
    except Exception as exc:
        info.update(complete=False, error=str(exc))
        raise
    finally:
        stop.set()
        if worker:
            worker.join(5)
        info.update(end_unix=time.time(), failed=sorted(failed),
                    invalid_timed_events=sum(1 for r in runs if r["phase"] == "time" and not r.get("event_valid")))
        save(out/"manifest.json", info)
        for row in summary:
            row["all_checks_ok"] = row["variant"] not in failed
        write(out/"runs.csv", runs)
        write(out/"checks.csv", [r for r in runs if r["phase"] in ("check", "postcheck")])
        write(out/"pairs.csv", pairs)
        write(out/"summary.csv", summary)
        if gpu:
            try:
                for path, handle in handles.items():
                    if path != args.module:
                        gpu.call("hipModuleUnload", handle)
            finally:
                gpu.close()


if __name__ == "__main__":
    main()
