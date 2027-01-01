"""Isolated Qwen4 GQA8 prompt attention, Q8/Q8, one split, synthetic inputs.

All comparisons are against gqa8_tile_fast. Only the attention kernel is timed.
By default run six independent AB/BA pairs per candidate and shape. --screen
keeps one exploratory pair. Validation and warm-up never enter those pairs.
"""
import argparse
import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from statistics import median, pstdev
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import metadata
from device import N, P
from replay import load, monitor, save, sha
from report import write
from routed import RoutedDevice, signatures


# Literal v1 ABI, independently checked against resident/gqa.rs and qsa.hip.
FAST = "gqa8_tile_fast"
HEADS, WIDTH, PARTIAL = 16, 256, 264
PAGE, SELECTED, LIMIT, STRIDE = 4, 2048, 2051, 2052
SENTINEL = 0xCCCCCCCC
POLICIES = ("scatter", "same", "tail", "last")
PTR, VAL = (8, "global_buffer"), (4, "by_value")
ABI = [PTR, PTR, PTR, VAL, VAL, PTR]


@dataclass(frozen=True)
class Case:
    start: int
    rows: int
    policy: str = "scatter"
    probe: str = ""

    def __post_init__(self):
        if not (128 <= self.rows <= 8192 and 0 <= self.start <= 262144-self.rows):
            raise ValueError("GQA8 tile_fast needs 128..8192 rows inside the 262144-token context")
        if self.policy not in POLICIES:
            raise ValueError(f"unknown page policy {self.policy}")

    @property
    def name(self):
        return f"{self.probe or 'time'}-{self.start}-{self.rows}-{self.policy}"

    @property
    def dense(self):
        return min(self.rows, max(0, LIMIT-self.start))

    @property
    def first(self):
        # HIP receives the visible token count, including the current query.
        return self.start+1


PROBES = (
    Case(0, 129, "tail", "mask"),
    Case(2050, 129, "tail", "mask"),
    Case(0, 129, "tail", "peaks"),
    Case(2048, 131, "tail", "flag"),
    Case(2050, 129, "tail", "key_nan"),
    Case(2050, 129, "tail", "value_inf"),
    Case(0, 129, "tail", "future_inf"),
    Case(4094, 129, "same", "wrap_inf"),
    Case(4095, 128, "last", "one_page"),
    Case(65535, 129, "same", "shared"),
    Case(8194, 131, "scatter", "unaligned"),
)


def windows(ts, windows):
    if ts is None and windows is None:
        ts, windows = [473, 2060, 8192], ["65536:8192"]
    cases = [Case(0, n) for n in ts or []]
    for spec in windows or []:
        start, rows, *policy = spec.split(":")
        if len(policy) > 1:
            raise ValueError("use start:rows[:policy]")
        cases.append(Case(int(start), int(rows), *(policy or ["scatter"])))
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate timing case")
    return cases


def positions(case, rng):
    """Ordered complete pages, then only the visible part of the current page."""
    ids = np.zeros((case.rows-case.dense, STRIDE), dtype="<u4")
    pages = np.arange(SELECTED//PAGE, dtype=np.uint32)
    offsets = np.arange(PAGE, dtype=np.uint32)
    for i, row in enumerate(ids):
        tokens = case.first + case.dense + i
        full, tail = divmod(tokens, PAGE)
        if case.policy == "scatter":
            choice = np.sort(rng.choice(full, len(pages), replace=False))
        elif case.policy == "same":
            # All queries choose the same complete pages even after a page turn.
            choice = pages * ((case.first+case.dense)//PAGE) // len(pages)
        elif case.policy == "last":
            choice = pages.copy()
            choice[-1] = full-1-i%2
        else:
            choice = pages + (full-len(pages))
        row[:SELECTED].reshape(-1, PAGE)[:] = choice[:, None] * PAGE + offsets
        row[SELECTED:SELECTED+tail] = full*PAGE + offsets[:tail]
    if case.probe == "flag":
        ids[[1, 4, -1], LIMIT] = 1
    return ids


def make_inputs(case, seed):
    """Independent case seeds keep data unchanged when narrowing a rerun."""
    rng = np.random.default_rng([seed, case.start, case.rows])
    q = rng.standard_normal((case.rows, HEADS, 2*WIDTH), dtype=np.float32)
    # Per token K0, K1, V0, V1. Each head contains eight Q8 blocks with
    # little-endian binary16 scales and 32 signed codes in [-127, 127].
    cache = rng.integers(-127, 128, (case.start+case.rows, 4, 8, 34),
                         dtype=np.int8).view(np.uint8)
    scales = cache[..., :2].view("<f2")[..., 0]
    scales[:] = rng.uniform(0.004, 0.016, scales.shape)
    codes = cache[..., 2:].view(np.int8)
    codes[..., -1] = np.where(codes[..., -1] < 0, -127, 127)
    ids = positions(case, rng)
    if case.probe == "mask":
        # Equal probabilities and exactly representable partial sums. Changing
        # the causal tail or reading a spare position is visible in the sum.
        q.fill(0)
        cache.fill(0)
        scales[:, 2:] = ((1+np.arange(len(cache)) % 7)/128)[:, None, None]
        codes[:, 2] = 127
        codes[:, 3] = -127
    elif case.probe == "peaks":
        # Pairing two queries in a wave must keep each lazy softmax predicate
        # separate. At key 16 one row wants a new reference, its partner does
        # not. At 32 the second row needs its own reference update.
        q.fill(0)
        cache[:, :2] = 0
        scales[[16, 32], :2, 0] = 1/64
        codes[[16, 32], :2, 0, 31] = 127
        codes[16, :2, 0, 0] = codes[32, :2, 0, 1] = 64
        early = np.isin(np.arange(case.rows) % 4, [0, 3])
        q[:, :, 0] = (16*np.log(2)*np.where(early, 16, 3))[:, None]
        q[:, :, 1] = (16*np.log(2)*np.where(early, 3, 16))[:, None]
    elif case.probe == "key_nan":
        scales[0, 0] = np.nan
    elif case.probe in ("value_inf", "future_inf", "wrap_inf"):
        # store_kv represents a bad block with +Inf and zero codes. Exercise
        # discarded position zero, a future value and the last tail before 3→0.
        marker = {"value_inf": 0, "future_inf": 17, "wrap_inf": case.start}[case.probe]
        scales[marker, 2] = np.inf
        codes[marker, 2] = 0
    return q, cache, ids


def oracle(case, y, ids):
    """Check the control independently, including masked poison and row flags."""
    values, peak, mass = y[..., :WIDTH], y[..., WIDTH], y[..., WIDTH+1]
    bad_mass = np.zeros(mass.shape, dtype=bool)
    bad_sum = np.zeros(mass.shape, dtype=bool)
    bad_mass[case.dense:] = ids[:, LIMIT, None] != 0
    if case.probe == "future_inf":
        bad_sum[17:, :8] = True
    if case.probe in ("key_nan", "value_inf", "wrap_inf"):
        bad_sum[0, :8] = True
        if case.probe == "key_nan":
            bad_mass[0, :8] = True
    if not np.isfinite(peak).all() or not np.all(np.isnan(mass[bad_mass])) or not (
            np.isfinite(mass[~bad_mass]) & (mass[~bad_mass] > 0)).all():
        raise ValueError("incorrect reference maximum, softmax mass or error word")
    if not np.isnan(values[bad_sum]).all() or not (np.isfinite(values).all(axis=2) == ~bad_sum).all():
        raise ValueError("incorrect masked/nonfinite value propagation")
    if case.probe == "mask":
        for r in range(case.rows):
            n = case.first+r
            visible = np.arange(n) if r < case.dense else ids[r-case.dense, :SELECTED+n%PAGE]
            total = int((1+visible % 7).sum())*127/128
            if not ((mass[r] == len(visible)).all() and (peak[r] == 0).all() and
                    (values[r, :8] == total).all() and (values[r, 8:] == -total).all()):
                raise ValueError(f"causal sum mismatch in row {r}")
    elif case.probe == "peaks":
        for r in range(case.rows):
            first_peak = 16 if r % 4 in (0, 3) else 32
            if not (peak[r] == (16 if r >= first_peak else 0)).all():
                raise ValueError(f"lazy softmax mismatch in row {r}")


def compare(y, ref):
    bits = y.view("<u4")
    body = bits[..., :WIDTH+2]
    result = dict(output_sha256=hashlib.sha256(bits).hexdigest(), checked=body.size,
                  padding_changed=int(np.count_nonzero(bits[..., WIDTH+2:] != SENTINEL)),
                  unwritten=int(np.count_nonzero(body == SENTINEL)), different=0)
    if ref is not None:
        diff = bits != ref.view("<u4")
        result["different"] = int(np.count_nonzero(diff))
        if result["different"]:
            where = tuple(int(x) for x in np.unravel_index(diff.argmax(), diff.shape))
            result.update(first_diff=str(where), got=hex(int(bits[where])),
                          expected=hex(int(ref.view("<u4")[where])))
    result["ok"] = not (result["different"] or result["padding_changed"] or result["unwritten"])
    return result


def symbols(names, requested):
    chosen = sorted(n for n in names if n.startswith("gqax_"))
    if requested:
        chosen = ["gqax_"+n.removeprefix("gqax_") for n in requested]
    if not chosen or len(chosen) != len(set(chosen)) or set(chosen)-set(names):
        raise ValueError(f"empty, repeated or missing variants {chosen}")
    return chosen


def inspect(path, requested=None, *, control=False):
    notes = path.with_suffix(".notes")
    isa = path.with_suffix(".isa")
    text = notes.read_text()
    abi, meta = signatures(text), metadata(text)
    names = [FAST] if control else [FAST, *symbols(abi, requested)]
    assembly = isa.read_text() if isa.is_file() else None
    source = dict(module=str(path.resolve()), module_sha256=sha(path), notes_sha256=sha(notes),
                  isa_sha256=sha(isa) if assembly is not None else None)
    records = {}
    for name in names:
        m = meta.get(name, {})
        if abi.get(name) != ABI or m.get("wavefront_size") != 32:
            raise ValueError(f"{path.name} {name} needs six arguments and Wave32")
        row = dict(source, kernel=name, wave=32, vgpr=m["vgpr_count"], sgpr=m["sgpr_count"],
                   lds=m["group_segment_fixed_size"], private=m["private_segment_fixed_size"],
                   spill=m["vgpr_spill_count"]+m["sgpr_spill_count"], scratch=None, wmma=None)
        if assembly is not None:
            label = "<"+name+">:"
            if label not in assembly:
                raise ValueError(f"{name} absent from {isa}")
            body = assembly.split(label, 1)[1].split("\n\n", 1)[0]
            row.update(scratch=body.count("scratch_load")+body.count("scratch_store"),
                       wmma=body.count("v_wmma_f32_16x16x16_f16"),
                       transpose=body.count("v_wmma_f16_16x16x16_f16"))
        records[name] = row
    return records


def modules(path, control, requested):
    records = inspect(path, requested)
    current = records.pop(FAST)
    rows = {"control": current}
    if control is not None:
        old = inspect(control, control=True)[FAST]
        if old["module_sha256"] != current["module_sha256"]:
            rows = {"control": old, "linked_fast": current}
    return {**rows, **records}


def launchers(gpu, records, external, case, inputs, dst):
    jobs = {}
    base = gpu.module
    try:
        for label, row in records.items():
            # Both modules export the same control name. inspect() independently
            # verified its ABI in each object's notes before loading either one.
            gpu.module = external if label == "control" and external else base
            jobs[label] = gpu.kernel(row["kernel"], (2, case.rows), 32, *inputs,
                                     case.first, case.dense, dst)
    finally:
        gpu.module = base
    return jobs


def schedule(names, rounds):
    for r in range(rounds):
        cut = (r//2) % len(names)
        order = names[cut:]+names[:cut]
        for name in (order[::-1] if r%2 else order):
            yield r+1, name, ("BA" if r%2 else "AB")


def summarize(pairs, rounds):
    result = []
    for key in dict.fromkeys((x["case"], x["variant"]) for x in pairs):
        group = [x for x in pairs if (x["case"], x["variant"]) == key]
        if [(x["pair"], x["order"]) for x in group] != [
                (i+1, "BA" if i%2 else "AB") for i in range(rounds)]:
            raise ValueError(f"missing or misordered pairs {key}")
        row = dict(group[0])
        for k in ("pair", "order"):
            del row[k]
        row.update(n=rounds, screen=rounds == 1)
        for k in ("a_us", "b_us", "a_host_us", "b_host_us", "delta_us", "speedup", "speedup_pct"):
            values = [x[k] for x in group]
            row[k] = median(values)
            row[k+"_min"] = min(values)
            row[k+"_max"] = max(values)
            row[k+"_sd"] = pstdev(values) if rounds > 1 else None
        for order in ("AB", "BA"):
            values = [x["speedup_pct"] for x in group if x["order"] == order]
            row[order+"_pct"] = median(values) if values else None
        result.append(row)
    return result


def run_case(gpu, records, external, case, seed, rounds, repeat, failed, pairs, record):
    arrays = make_inputs(case, seed)
    ids = arrays[-1]
    hashes = [hashlib.sha256(x).hexdigest() for x in arrays]
    inputs = [gpu.upload(a) if a.nbytes else gpu.buf(4) for a in arrays]
    shape = (case.rows, HEADS, PARTIAL)
    size = 4*case.rows*HEADS*PARTIAL
    dst = gpu.buf(size)
    jobs = launchers(gpu, records, external, case, inputs, dst)
    info = dict(case=case.name, start=case.start, first=case.first, t=case.rows, dense=case.dense,
                sparse=len(ids), page_policy=case.policy, probe=case.probe, grid_x=2, grid_y=case.rows,
                threads=32, q_sha256=hashes[0], kv_sha256=hashes[1], positions_sha256=hashes[2])
    ref = None
    outputs = {}

    def run(label, phase, count=1, **trial):
        row = dict(info, phase=phase, variant=label, kernel=jobs[label].name, repeat=count,
                   module_sha256=records[label]["module_sha256"], blocks_per_cu=jobs[label].blocks_per_cu,
                   start_unix=time.time(), **trial)
        try:
            measurement = gpu.elapsed([jobs[label]], count)
            row.update(measurement, end_unix=time.time())
            gpu.check()
            row.update(guards=True)
            if phase != "check":
                row["output_sha256"] = outputs[label]
                record(row)
            return row
        except Exception as exc:
            record(dict(row, error=str(exc), ok=False))
            raise

    for label in jobs:
        gpu.call("hipMemset", dst, 0xcc, N(size))
        row = run(label, "check")
        y = gpu.download(dst, shape)
        row.update(compare(y, ref))
        if label == "control":
            try:
                oracle(case, y, ids)
            except ValueError as exc:
                row.update(ok=False, error=str(exc))
            ref = y
        outputs[label] = row["output_sha256"]
        record(row)
        if not row["ok"]:
            if label == "control":
                raise ValueError(f"invalid control {case.name} {row}")
            failed.add(label)
            print("mismatch", case.name, label, row["different"], flush=True)
    del y, ref

    names = [k for k in jobs if k != "control" and k not in failed]
    if rounds and not case.probe and names:
        for label in ("control", *names):
            run(label, "warmup", repeat)
        for pair, name, order in schedule(names, rounds):
            timed = {}
            for pos, arm in enumerate(order):
                label = "control" if arm == "A" else name
                timed[arm] = run(label, "time", repeat, pair=pair, order=order, arm=arm,
                                 position=pos, opponent=name)
            a, b = timed["A"], timed["B"]
            if min(a["event_us"], b["event_us"]) <= 0:
                raise ValueError(f"invalid event time {case.name} {name}")
            speedup = a["event_us"]/b["event_us"]
            pairs.append(dict(info, variant=name, pair=pair, order=order, repeat=repeat,
                              control_sha256=a["module_sha256"], module_sha256=b["module_sha256"],
                              output_sha256=b["output_sha256"], a_us=a["event_us"], b_us=b["event_us"],
                              a_host_us=a["host_us"], b_host_us=b["host_us"],
                              delta_us=b["event_us"]-a["event_us"], speedup=speedup,
                              speedup_pct=100*(speedup-1)))
    # Confirm read-only inputs after the complete group outside the timer.
    for source, p, digest in zip(arrays, inputs, hashes):
        if source.nbytes and hashlib.sha256(gpu.download(p, source.shape, source.dtype)).hexdigest() != digest:
            raise ValueError(f"input changed in {case.name}")
    gpu.clear()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="experiment folder containing v35.json, if available")
    parser.add_argument("--module", required=True, type=Path, help="object with .notes and optional .isa")
    parser.add_argument("--control-module", type=Path, help="separate previous object exporting gqa8_tile_fast")
    parser.add_argument("--out", required=True, type=Path, help="new or empty directory")
    parser.add_argument("--variants", nargs="+", help="selected names with or without gqax_")
    parser.add_argument("--t", type=int, nargs="+", help="zero-offset timings in rows")
    parser.add_argument("--window", nargs="+", help="start:rows[:scatter|same|tail|last]")
    parser.add_argument("--screen", action="store_true", help="one exploratory AB pair")
    parser.add_argument("--checks-only", action="store_true", help="run all checks without timed pairs")
    parser.add_argument("--repeat", type=int, default=1, help="launch count inside each timed interval")
    parser.add_argument("--seed", type=int, default=120104)
    parser.add_argument("--telemetry", type=Path, help="override monitor path in v35.json")
    args = parser.parse_args(argv)
    if args.seed < 0 or args.repeat < 1:
        parser.error("seed must be nonnegative and repeat must be positive")
    return args


def main(argv=None):
    args = arguments(argv)
    rounds = 0 if args.checks_only else 1 if args.screen else 6
    cases = [*PROBES, *windows(args.t, args.window)]
    records = modules(args.module, args.control_module, args.variants)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"choose a new or empty output folder {out}")
    telemetry = args.telemetry
    if not telemetry and (args.root/"v35.json").exists():
        path = load(args.root/"v35.json").get("telemetry")
        telemetry = Path(path) if path else None
    write(out/"isa.csv", [dict(variant=k, **row) for k, row in records.items()])
    manifest = dict(driver_sha256=sha(Path(__file__)), argv=sys.argv if argv is None else list(map(str, argv)),
                    python=sys.version, numpy=np.__version__, rocm=os.environ.get("ROCM_PATH"),
                    seed=args.seed, phases=["check", "warmup", "time"], pairs=rounds, repeat=args.repeat,
                    primary="HIP event_us, median of paired A/B ratios, A=control",
                    delta_us="B minus A", scope="synthetic GQA8 attention partials only, Q8 K and V",
                    policy="exclude failed bitwise/guard checks, retain all timed samples",
                    cases=[vars(c) for c in cases], records=records, start_unix=time.time(),
                    telemetry=str(telemetry) if telemetry else None)
    save(out/"manifest.json", manifest)
    stop = threading.Event()
    worker = None
    if telemetry:
        worker = threading.Thread(target=monitor, args=(stop, telemetry, out), daemon=True)
        worker.start()
    failed, rows, pairs = set(), [], []
    gpu, external = None, P()
    try:
        gpu = RoutedDevice(args.module)
        manifest["device"] = gpu.name
        if "linked_fast" in records:
            gpu.call("hipModuleLoad", ct.byref(external), os.fsencode(args.control_module))
        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            def record(row):
                print(json.dumps(row, allow_nan=False), file=trace, flush=True)
                rows.append(row)

            for case in cases:
                start = len(pairs)
                run_case(gpu, records, external, case, args.seed, rounds, args.repeat,
                         failed, pairs, record)
                stats = summarize(pairs[start:], rounds)
                print(case.name, {x["variant"]: round(x["speedup_pct"], 3) for x in stats},
                      "failed", sorted(failed), flush=True)
        summary = summarize(pairs, rounds)
        for row in summary:
            row["all_checks_ok"] = row["variant"] not in failed
        write(out/"summary.csv", summary)
        if failed:
            raise ValueError(f"bitwise or sentinel mismatches {sorted(failed)}")
        manifest["complete"] = True
    except Exception as exc:
        manifest.update(complete=False, error=str(exc))
        raise
    finally:
        stop.set()
        if worker:
            worker.join(5)
        manifest.update(failed=sorted(failed), end_unix=time.time())
        save(out/"manifest.json", manifest)
        write(out/"runs.csv", rows)
        write(out/"checks.csv", [x for x in rows if x["phase"] == "check"])
        write(out/"pairs.csv", pairs)
        if gpu:
            try:
                if external:
                    gpu.call("hipModuleUnload", external)
            finally:
                gpu.close()


if __name__ == "__main__":
    main()
