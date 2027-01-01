"""Replay Qwen4 DFlash context commits on P3. Use --dry-run for CPU checks.

Independent PCG64 taps, actual Q8_0 FC and all five K/V matrices, original
BF16 norm conversion, P3 rotary/commit kernels. This is not an engine run.
"""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median, stdev
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.int8 import bench as lab
from shared.int8.spec import ROWS, TILE, Shape


FC, HIDDEN = "fc.weight", "enc.output_norm.weight"
LAYERS = tuple(lab.shape("draft_kv", layer=i) for i in range(5))
NORMS = tuple(f"blk.{i}.attn_k_norm.weight" for i in range(5))
RMS, ROPE, COMMIT = "dflash_rms", "dflash_rope", "dflash_commit"
PAIR = "si8p_short"
AUX = {RMS: ("ppp", 256), ROPE: ("pp44", 128), COMMIT: ("ppp4", 256)}
ARMS = {"stock": (False, False), "reuse": (True, False),
        "pair": (False, True), "both": (True, True)}
RING = (2048, 2, 256)
P, N = lab.P, lab.N


def to_bf16(a):
    """Match resident/dflash/weights.rs::to_bf16 for finite GGUF F32."""
    if a.dtype != np.dtype("<f4") or not np.isfinite(a).all():
        raise ValueError("nonfinite or non-F32 gain")
    b = a.view("<u4")
    high = ((b + 0x7fff + ((b >> 16) & 1)) >> 16).astype("<u2")
    if ((high & 0x7f80) == 0x7f80).any():
        raise ValueError("gain overflows BF16")
    return high


def weights(asset):
    data = lab.tensors(asset, Shape("fc", LAYERS[0].model, 0, (FC,), 10240, 2048, ROWS))
    for s in LAYERS:
        data.update(lab.tensors(asset, s))
    gains = {}
    with Path(asset["path"]).open("rb") as f:
        for key in (HIDDEN,) + NORMS:
            kind, dims, offset = asset["tensors"][key]
            length = 2048 if key == HIDDEN else 128
            if (kind, dims) != ("F32", [length]) or offset < 0:
                raise ValueError("unexpected gain " + key)
            f.seek(asset["data_start"] + offset)
            a = np.fromfile(f, dtype="<f4", count=length)
            if len(a) != length:
                raise ValueError("short gain " + key)
            gains[key] = lab.digest(a)
            data[key] = to_bf16(a)
    return data, gains


def metadata(path):
    # Unchanged P3 epilogue kernels. Verify their ELF metadata and ABI.
    notes = path.with_suffix(".notes")
    text = notes.read_text(encoding="utf8")
    fields, signatures = lab.metadata(text), lab.signatures(text)
    out = {}
    for name, (expected, threads) in AUX.items():
        m = fields[name]
        sig = "".join("p" if attr == "global_buffer" and size == 8 else str(size)
                      for size, attr in signatures[name])
        spills = m["sgpr_spill_count"] + m["vgpr_spill_count"]
        if (sig != expected or m["max_flat_workgroup_size"] < threads or spills
                or m["private_segment_fixed_size"] or m["wavefront_size"] != 32):
            raise ValueError(f"unexpected P3 metadata {name} {m}")
        out[name] = dict(kernel=name, reference=True, module=str(path), module_sha256=lab.sha(path),
                         notes_sha256=lab.sha(notes), signature=sig, block_x=threads, block_y=1,
                         vgpr=m["vgpr_count"], sgpr=m["sgpr_count"], wave=m["wavefront_size"],
                         static_lds=m["group_segment_fixed_size"], dynamic_lds=0, spills=spills,
                         private=m["private_segment_fixed_size"])
    return out


def schedule(arm, pack, layers):
    reuse, paired = ARMS[arm]
    seq = []
    for i, (singles, pair, tail) in enumerate(layers):
        if not reuse or not i:
            seq.append(pack)
        seq.extend([pair] if paired else singles)
        seq.extend(tail)
    return seq


def prepare(args):
    tokens = lab.vector(args.tokens, int)
    if any(not 9 <= n <= 128 or not 0 <= args.pos <= 1048576 - n for n in tokens):
        raise ValueError("expected 9..128 rows at a legal absolute position")
    paths = {"trial": args.module.resolve()}
    linked = (args.linked or paths["trial"].parent / "linked").resolve()
    isa = lab.assembly(paths["trial"], [PAIR])
    if isa[PAIR]["excluded"]:
        raise ValueError("private memory or spills")
    for unit, symbol in (("kernels", ROWS), ("mmq", TILE)):
        path = linked / (unit + ".hsaco")
        if lab.sha(path) != lab.sha(args.root / "pipeline/p3/linked" / path.name):
            raise ValueError("not the P3 control " + unit)
        paths[unit] = path
        isa.update(lab.assembly(path, [symbol], True))
    isa.update(metadata(paths["kernels"]))
    asset = lab.index(args.root)[LAYERS[0].model]
    data, gains = weights(asset)
    cases = []
    for n in tokens:
        if any(s.reference(n)[0] != TILE for s in LAYERS):
            raise ValueError("review DFlash dispatch")
        cases.append(dict(t=n, pos=args.pos, wrap=args.pos % 2048 + n > 2048,
                          seed=args.seed, matrix_grid=lab.geometry(PAIR, 2048, 256, n)[0]))
    plan = dict(argv=sys.argv, tokens=tokens, cases=cases, rounds=args.rounds, repeat=args.repeat,
                model=LAYERS[0].model, file=asset["path"], header_sha256=asset["header_sha256"],
                gain_source_sha256=gains, loaded_sha256={k: lab.digest(a) for k, a in data.items()},
                driver_sha256=lab.sha(Path(__file__)), bench_sha256=lab.sha(Path(lab.__file__)),
                spec_sha256=lab.sha(Path(__file__).with_name("spec.py")),
                input="independent synthetic PCG64 FP32 taps, actual Q8_0 GGUF weights",
                clocks="host_us per sequence primary, HIP event_us secondary; 3 subsamples each round",
                scopes=["kv", "commit"] if not args.kv_only else ["kv"],
                kv="5 pairs with original P3 RoPE and ring commit, excludes FC and hidden RMS",
                commit="also includes P3 FC activation pack, FC projection and hidden RMS",
                arms={name: dict(kv_packs=1 if reuse else 5, matrix_launches=5 if pair else 10)
                      for name, (reuse, pair) in ARMS.items()})
    return paths, isa, data, plan


def aux(gpu, module, name, grid, *params):
    sig, threads = AUX[name]
    if "".join("p" if isinstance(a, P) else "4" for a in params) != sig:
        raise ValueError("wrong launch arguments " + name)
    saved = gpu.module
    try:
        gpu.module = module
        job = gpu.kernel(name, (grid, 1), threads, *params)
        job.kernel = name
        return job
    finally:
        gpu.module = saved


def read_ring(bits, n, pos):
    """Return chronological rows and check every untouched byte and active output."""
    if bits.dtype != np.uint32 or bits.shape != RING:
        raise ValueError("unexpected cache shape")
    slots = (pos + np.arange(n)) % RING[0]
    first = int(slots[0])
    end = first + n
    gaps = (bits[end - RING[0]:first],) if end > RING[0] else (bits[:first], bits[end:])
    if any((gap != 0xffffffff).any() for gap in gaps):
        raise ValueError("modified uncommitted row")
    active = bits[slots]
    lab.check_output(active)
    return active


def create(gpu, modules, data, case):
    n, pos = case["t"], case["pos"]
    taps = np.random.default_rng([case["seed"], n, pos]).standard_normal((n, 10240), dtype="f4")
    taps[0, :32] = 0
    source = gpu.upload(taps)
    w = {key: gpu.upload(a) for key, a in data.items()}
    x = gpu.buf(4 * n * 2048)
    k, v = [gpu.buf(4 * n * 256) for _ in range(2)]
    q = gpu.buf(80 * (n + 64) * 144)
    ring = [gpu.buf(4 * int(np.prod(RING))) for _ in LAYERS]

    def pack(a, cols):
        return lab.job(gpu, modules, ROWS, cols, 256, n, a, q, cols, cols, 1, P(), n + 64, 0)

    def mat(name, dest, cols=2048, rows=256):
        return lab.job(gpu, modules, TILE, cols, rows, n, w[name], q, dest, cols, rows, n, n + 64, P())

    prefix = [pack(source, 10240), mat(FC, x, 10240, 2048),
              aux(gpu, modules[RMS], RMS, n, x, w[HIDDEN], x)]
    pack_x = pack(x, 2048)
    layers = []
    for i, s in enumerate(LAYERS):
        a, b = s.names
        singles = [mat(a, k), mat(b, v)]
        pair = lab.job(gpu, modules, PAIR, 2048, 256, n, w[a], w[b], q, k, v, 2048, 256, n, n + 64)
        tail = [aux(gpu, modules[ROPE], ROPE, 2 * n, k, w[NORMS[i]], 2, pos),
                aux(gpu, modules[COMMIT], COMMIT, n, k, v, ring[i], pos)]
        layers.append((singles, pair, tail))

    def poison():
        for p in (k, v):
            gpu.call("hipMemset", p, 255, N(4 * n * 256))

    prepare = gpu.elapsed(prefix)
    fc_pack = lab.packed(gpu, q, n, 10240)
    x_bits = gpu.download(x, (n, 2048), np.uint32)
    lab.check_output(x_bits)
    gpu.elapsed([pack_x])
    packed = lab.packed(gpu, q, n, 2048)
    fc_pack[:16] = packed
    packed_hash = lab.digest(fc_pack)
    samples = 0
    expected = []
    for i, (singles, pair, tail) in enumerate(layers):
        poison()
        gpu.elapsed(singles)
        baseline = [gpu.download(p, (n, 256), np.uint32) for p in (k, v)]
        for a, name in zip(baseline, LAYERS[i].names, strict=True):
            ind, oracle = lab.sampled_reference(data[name], packed, n)
            lab.check_output(a)
            lab.check_output(a[ind], oracle)
            samples += oracle.size
        poison()
        gpu.elapsed([pair])
        for p, a in zip((k, v), baseline, strict=True):
            lab.check_output(gpu.download(p, (n, 256), np.uint32), a)
        gpu.elapsed(tail)
        rotated = gpu.download(k, (n, 256), np.uint32)
        lab.check_output(rotated)
        expected.append(np.stack([rotated, baseline[1]], axis=1))
    gpu.check()
    case.update(input_sha256=lab.digest(taps), x_sha256=lab.digest(x_bits),
                packed_sha256=lab.digest(packed), output_sha256=lab.digest(np.stack(expected)),
                cpu_samples=samples, values_per_check=len(LAYERS) * n * 512, gpu=gpu.name,
                checked_pre_rope=True, redzone_bytes_each_side=256)

    def reset():
        poison()
        for p in ring:
            gpu.call("hipMemset", p, 255, N(4 * int(np.prod(RING))))
        # The input is immutable. Poison only the occupied parts of the
        # first sixteen panels, leaving FC data and all +64 guards intact.
        for panel in range(16):
            gpu.call("hipMemset", P(q.value + 144 * (n + 64) * panel), 255, N(144 * n))

    def check():
        gpu.check()
        for p, ref in zip(ring, expected, strict=True):
            active = read_ring(gpu.download(p, RING, np.uint32), n, pos)
            lab.check_output(active, ref)
        lab.check_output(gpu.download(x, (n, 2048), np.uint32), x_bits)
        if lab.digest(lab.packed(gpu, q, n, 10240)) != packed_hash:
            raise ValueError("packed panel changed")

    def immutable():
        if lab.digest(gpu.download(source, taps.shape)) != case["input_sha256"]:
            raise ValueError("taps changed")
        for name, a in data.items():
            if lab.digest(gpu.download(w[name], a.shape, a.dtype)) != lab.digest(a):
                raise ValueError("weight changed " + name)

    sequences = {key: schedule(key, pack_x, layers) for key in ARMS}
    return prefix, sequences, prepare, reset, check, immutable


def stats(times, arm, orders):
    control, current = times["stock"], times[arm]
    rel = [a/b for a, b in zip(control, current, strict=True)]
    diff = [b-a for a, b in zip(control, current, strict=True)]
    row = dict(rounds=len(current), exploratory=len(current) == 1,
               us=median(current), min_us=min(current), max_us=max(current),
               sd_us=stdev(current) if len(current) > 1 else None,
               vs_control=median(rel), vs_control_min=min(rel), vs_control_max=max(rel),
               delta_us=median(diff), trials_us=json.dumps(current),
               paired_delta_us=json.dumps(diff), paired_ratios=json.dumps(rel))
    for direction, ab in (("AB", True), ("BA", False)):
        group = [v for seq, v in zip(orders, rel, strict=True)
                 if (seq.index("stock") < seq.index(arm)) == ab]
        row[direction + "_ratio"] = median(group) if group and arm != "stock" else None
    return row


def measure(gpu, modules, data, plan, case, trace):
    prefix, arms, first, reset, check, immutable = create(gpu, modules, data, case)
    lab.emit(trace, **case, phase="prepare", timing=first)
    orders = list(lab.orders(ARMS, plan["rounds"]))
    info = {}
    for stage in plan["scopes"]:
        for arm, jobs in arms.items():
            seq = (prefix if stage == "commit" else []) + jobs
            row = dict(case, **plan["arms"][arm], stage=stage, arm=arm, launches=len(seq),
                       sequence="|".join(j.kernel for j in seq))
            info[stage, arm] = row, seq
    series = {(stage, clock): {arm: [] for arm in ARMS}
              for stage in plan["scopes"] for clock in ("host_us", "event_us")}

    def execute(stage, arm, **record):
        row, seq = info[stage, arm]
        rec = dict(row, **record)
        try:
            reset()
            rec["start_unix"] = time.time()
            timing = (gpu.elapsed(seq) if record["phase"] == "first_use"
                      else lab.timed(gpu, seq, plan["repeat"]))
            rec.update(end_unix=time.time(), timing=timing)
            check()
            lab.emit(trace, **rec, bitwise=True, guard_ok=True, status="recorded")
            if "times" in timing:
                for clock in ("host_us", "event_us"):
                    value = median(t[clock] for t in timing["times"])
                    series[stage, clock][arm].append(value)
        except Exception as exc:
            lab.emit(trace, **rec, status="failed", error=str(exc))
            raise

    for stage, arm in info:
        execute(stage, arm, phase="first_use")
    immutable()
    for i, seq in enumerate(orders):
        for stage in (plan["scopes"] if i % 2 == 0 else plan["scopes"][::-1]):
            for j, arm in enumerate(seq):
                execute(stage, arm, phase="paired", trial=i + 1, position=j + 1,
                        order=None if arm == "stock" else "AB" if seq.index("stock") < j else "BA")
    immutable()
    return [dict(info[stage, arm][0], **stats(times, arm, orders), clock=clock,
                 bitwise=True, changed=0, nonfinite=0, guard_ok=True)
            for (stage, clock), times in series.items() for arm in ARMS]


def run(args):
    paths, isa, data, plan = prepare(args)
    out = args.out.resolve()
    out.mkdir(parents=True)
    (out/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    lab.write(out/"isa.csv", list(isa.values()))
    print(plan["tokens"], plan["scopes"], plan["rounds"], "rounds", flush=True)
    if args.dry_run:
        return
    telemetry = Path(lab.load(args.root/"v35.json")["telemetry"])
    gpu = lab.Device(paths["trial"])
    modules = {PAIR: gpu.module}
    handles, rows = [], []
    stop = threading.Event()
    mon = threading.Thread(target=lab.monitor, args=(stop, telemetry, out), daemon=True)
    mon.start()
    try:
        for unit, names in (("kernels", [ROWS, *AUX]), ("mmq", [TILE])):
            handle = P()
            gpu.call("hipModuleLoad", ct.byref(handle), os.fsencode(paths[unit]))
            handles.append(handle)
            modules.update(dict.fromkeys(names, handle))
        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            for case in plan["cases"]:
                try:
                    results = measure(gpu, modules, data, plan, dict(case), trace)
                    rows.extend(results)
                    print(case["t"], [(row["stage"], row["arm"], round(row["vs_control"], 4))
                                      for row in results if row["clock"] == "host_us"], flush=True)
                except Exception as exc:
                    lab.emit(trace, **case, phase="abort", error=str(exc))
                    raise
                finally:
                    gpu.clear()
    finally:
        stop.set()
        mon.join(5)
        try:
            lab.write(out/"summary.csv", rows)
            if (out/"runs.jsonl").is_file():
                lab.write(out/"raw.csv", list(lab.raw_table(out/"runs.jsonl")))
        finally:
            for handle in handles:
                gpu.call("hipModuleUnload", handle)
            gpu.close()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--module", type=Path, required=True)
    p.add_argument("--linked", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokens", default="128,91,32,9")
    p.add_argument("--pos", type=int, default=65517)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--repeat", type=int, default=6)
    p.add_argument("--seed", type=int, default=194201)
    p.add_argument("--kv-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.rounds < 1 or (args.rounds > 1 and args.rounds % 2) or args.repeat < 1 or args.seed < 0:
        p.error("expected one or an even number of rounds, positive repeats and nonnegative seed")
    return args


if __name__ == "__main__":
    run(arguments())
