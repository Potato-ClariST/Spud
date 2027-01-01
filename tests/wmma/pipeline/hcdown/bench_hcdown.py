"""Isolated HC down Q8_0/D4 replay. CPU --dry-run never opens a GPU.

The input uses the linked norm_pack_prompt with real normalization gains and
deterministic independent streams. Only the matrix kernel is timed. Warm-up
and inner repetitions are recorded separately from independent paired rounds.
"""
import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
from statistics import median, stdev
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from q5_bench import check_output, digest, emit, orders, raw_table, vector
from bench import metadata
from device import Device, I, N, P, U
from replay import load, monitor, sha
from report import write
from routed import signatures


REF, PACK = "mmq_q8", "norm_pack_prompt"
TILES = {"small": (16, 64), "square": (32, 32), "rows": (64, 32),
         "tokens": (32, 64), "reg": (32, 64), "single": (32, 64), "wide": (64, 64)}
PIPE = {"early": (32, 64), "pre": (32, 64), "swap": (32, 64), "slim": (16, 64),
        "short": (32, 32), "horiz": (32, 128), "tall": (64, 64), "broad": (64, 128),
        "flow": (32, 64), "lock": (32, 64), "micro": (16, 32), "bank": (32, 64),
        "large": (64, 128), "large2": (64, 128), "unit": (16, 16), "tiny": (16, 32),
        "half": (16, 64), "quarter": (16, 128), "narrow": (32, 32), "middle": (32, 96),
        "next": (32, 128), "extra": (48, 96), "extra2": (48, 96), "lane": (16, 32),
        "even": (16, 32)}
PTR, U32 = (8, "global_buffer"), (4, "by_value")


def geometry(name, n):
    if n < 2 or n > 1023:
        raise ValueError("use the real HC read_tiled slice length (2..1023)")
    if name == PACK:
        return (4*n, 1), (256, 1), 0
    variant = name.removeprefix("hcxd_")
    r, t = (64, 64) if name == REF else (TILES | PIPE)[variant]
    grid = ((260+r-1)//r, (n+t-1)//t)
    threads = t*2 if variant in PIPE else 128
    return (grid, (32, 4), 32768) if name == REF else (grid, (threads, 1), 0)


def inspect(path, names):
    notes, isa = (path.with_suffix(ext) for ext in (".notes", ".isa"))
    text, asm = (p.read_text(encoding="utf8") for p in (notes, isa))
    abi, fields = signatures(text), metadata(text)
    hashes = dict(module=str(path), module_sha256=sha(path), notes_sha256=sha(notes), isa_sha256=sha(isa))
    result = {}
    for name in names:
        expected = [PTR]*6+[U32]*3 if name == PACK else [PTR]*3+[U32]*4+[PTR]
        mark = "<"+name+">:"
        if abi.get(name) != expected or asm.count(mark) != 1:
            raise ValueError(f"invalid ABI or symbol {path} {name}")
        body = asm.split(mark, 1)[1].split("\n\n", 1)[0]
        m = fields[name]
        _, block, dynamic = geometry(name, 768)
        rec = dict(hashes, kernel=name, block_x=block[0], block_y=block[1],
                   vgpr=m["vgpr_count"], sgpr=m["sgpr_count"], wave=m["wavefront_size"],
                   static_lds=m["group_segment_fixed_size"], dynamic_lds=dynamic,
                   spills=m["sgpr_spill_count"]+m["vgpr_spill_count"],
                   private=m["private_segment_fixed_size"], scratch=body.count("scratch_"),
                   i8_wmma=body.count("v_wmma_i32_16x16x16_iu8"),
                   fmac=body.count("fmac_f32"), barriers=body.count("s_barrier_signal"),
                   global_loads=body.count("global_load"))
        if (rec["wave"] != 32 or rec["spills"] or rec["private"] or rec["scratch"]
                or (name != PACK and (not rec["i8_wmma"] or rec["fmac"] != 4*rec["i8_wmma"]))
                or rec["static_lds"]+dynamic > 65536 or m["max_flat_workgroup_size"] < math.prod(block)):
            raise ValueError(f"review ISA {rec}")
        result[name] = rec
    return result


def unpack_check(w):
    """Replay the two aligned 4-dword loads and shared boundary of each pair."""
    if w.shape != (260, 256, 34) or w.dtype != np.uint8:
        raise ValueError("wrong GGUF Q8_0 shape")
    words = w.reshape(-1, 68).view("<u4")
    even = (words[:, :8] >> 16) | (words[:, 1:9] << 16)
    if (not np.array_equal(even.view("u1"), w[:, ::2, 2:].reshape(-1, 32))
            or not np.array_equal(words[:, 9:].view("u1"), w[:, 1::2, 2:].reshape(-1, 32))
            or not np.array_equal(words[:, 0] & 65535, w[:, ::2, :2].copy().view("<u2").ravel())
            or not np.array_equal(words[:, 8] >> 16, w[:, 1::2, :2].copy().view("<u2").ravel())):
        raise ValueError("Q8_0 byte mapping changed")


def weights(asset, name):
    path = Path(asset["path"])
    if path.stat().st_size != asset["size"]:
        raise ValueError("GGUF file size changed")
    data = []
    with path.open("rb") as f:
        start = asset["data_start"]
        if digest(f.read(start)) != asset["header_sha256"]:
            raise ValueError("wrong GGUF header")
        for suffix, fmt, dims, dtype, count in (
                ("down_inject", "Q8_0", [8192, 260], "u1", 260*256*34),
                ("norm", "F32", [8192], "<f4", 8192)):
            key = f"{name}_{suffix}.weight"
            kind, shape, offset = asset["tensors"][key]
            if (kind, shape) != (fmt, dims) or offset < 0:
                raise ValueError(f"unexpected GGUF tensor {key}")
            f.seek(start+offset)
            data.append(np.fromfile(f, dtype, count))
            if data[-1].size != count:
                raise ValueError("short tensor "+key)
    w, gain = data[0].reshape(260, 256, 34), data[1]
    unpack_check(w)
    if not np.isfinite(w[:, :, :2].view("<f2")).all() or not np.isfinite(gain).all():
        raise ValueError("nonfinite tensor")
    return w, gain


def stream_input(seed, n):
    rng = np.random.Generator(np.random.PCG64([seed, n]))
    x = rng.standard_normal((n, 4, 2048), dtype=np.float32)
    x[0, 0] = 0
    x[0, 1, :32] = -0.
    x[0, 2] *= 1.e-5
    x[0, 3] *= 500
    return x


def check_pack(q, n):
    if (q.dtype != np.uint8 or q.shape != (64, n+64, 144)
            or not np.all(q[:, n:] == 0xa5) or (q[:, :n, 16:] == 128).any()):
        raise ValueError("incorrect D4 input or padding overwritten")
    scales = q[:, :n, :16].view("<f4")
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("invalid D4 scales")


def cpu_samples(w, q, n):
    """Independent ordered dots, including all four write gates."""
    tok = np.unique([0, n//2, n-1])
    rows = np.array([0, 7, 8, 15, 16, 63, 64, 255, 256, 257, 258, 259])
    a = w[rows, :, 2:].view("i1").astype("i4")
    b = q[:, tok, 16:].transpose(1, 0, 2).reshape(len(tok), 256, 32).view("i1").astype("i4")
    da = w[rows, :, :2].view("<f2").reshape(-1, 256).astype("f4")
    db = q[:, tok, :16].transpose(1, 0, 2).reshape(len(tok), 1024).view("<f4")
    dot = (a[None, :, :, :]*b[:, None, :, :]).sum(axis=-1, dtype="i4")
    scaled = dot.astype("f4")*da[None, :, :]
    # Use native fmaf where available for a single rounding after multiply/add.
    fma = ct.CDLL("ucrtbase" if os.name == "nt" else "libm.so.6").fmaf
    fma.argtypes, fma.restype = [ct.c_float]*3, ct.c_float
    y = np.zeros((len(tok), len(rows)), dtype="f4")
    for t, r in np.ndindex(y.shape):
        value = 0.
        for u, v in zip(scaled[t, r], db[t], strict=True):
            value = fma(float(u), float(v), value)
        y[t, r] = value
    return np.ix_(tok, rows), y.view("u4")


def job(gpu, handle, name, n, *args):
    grid, block, lds = geometry(name, n)
    fn, blocks = P(), I()
    gpu.call("hipModuleGetFunction", ct.byref(fn), handle, name.encode())
    gpu.call("hipModuleOccupancyMaxActiveBlocksPerMultiprocessor", ct.byref(blocks),
             fn, math.prod(block), N(lds))
    params = [x if isinstance(x, P) else U(x) for x in args]
    raw = (P*len(params))(*(ct.addressof(x) for x in params))

    def launch():
        if len(params) != len(raw):
            raise RuntimeError("invalid launch parameters")
        gpu.call("hipModuleLaunchKernel", fn, *grid, 1, *block, 1, lds, gpu.stream, raw, P())
    launch.blocks_per_cu = blocks.value
    return launch


def measure(gpu, modules, isa, trace, info, x, w, gain, names, rounds, repeat):
    n = len(x)
    streams, weights_ptr, gain_ptr = map(gpu.upload, (x, w, gain))
    scales, q, y = gpu.buf(16*n), gpu.buf(64*(n+64)*144), gpu.buf(4*n*260)
    norm = job(gpu, modules[PACK], PACK, n, streams, P(), P(), gain_ptr, scales, q, 2048, 1, n+64)
    first = gpu.elapsed([norm])
    gpu.check()
    packed = gpu.download(q, (64, n+64, 144), np.uint8)
    check_pack(packed, n)
    select, expected = cpu_samples(w, packed, n)
    info = dict(info, gpu=gpu.name, t=n, input_sha256=digest(x), packed_sha256=digest(packed),
                guard_bytes_each_side=256, checked=n*260, cpu_samples=expected.size)
    emit(trace, **info, phase="pack_only", kernel=PACK, timing=first)
    jobs = {name: job(gpu, modules[name], name, n, weights_ptr, q, y, 8192, 260, n, n+64, P())
            for name in names}
    ref = None

    def execute(name, phase, **details):
        nonlocal ref
        data = dict(info, kernel=name, phase=phase, module_sha256=isa[name]["module_sha256"], **details)
        try:
            gpu.call("hipMemset", y, 255, N(4*n*260))
            data["start_unix"] = time.time()
            op = jobs[name]
            if phase == "first_use":
                timing = gpu.elapsed([op])
            else:
                warm = gpu.elapsed([op])
                times = [gpu.elapsed([op], repeat) for _ in range(3)]
                timing = dict(warm=warm, repeat=repeat, times=times,
                              host_us=median(s["host_us"] for s in times))
            data.update(timing=timing, end_unix=time.time())
            if not all(0 < s["host_us"] < math.inf for s in
                       (timing, timing.get("warm", timing), *timing.get("times", []))):
                raise ValueError("invalid timing")
            gpu.check()
            got = gpu.download(y, (n, 260), np.uint32)
            check_output(got, ref)
            if ref is None:
                check_output(got[select], expected)
                ref = got
            emit(trace, **data, output_sha256=digest(got), guard_ok=True, bitwise=True, status="recorded")
            return timing["host_us"]
        except Exception as exc:
            emit(trace, **data, status="failed", error=str(exc))
            raise

    for name in names:
        execute(name, "first_use")
    series = {name: [] for name in names}
    seqs = list(orders(names, rounds))
    for i, seq in enumerate(seqs, 1):
        for pos, name in enumerate(seq, 1):
            series[name].append(execute(name, "paired", trial=i, position=pos,
                                        order="AB" if seq.index(REF)<seq.index(name) else "BA"))
    result = []
    for name, values in series.items():
        ratios = [a/b for a, b in zip(series[REF], values, strict=True)]
        deltas = [b-a for a, b in zip(series[REF], values, strict=True)]
        row = dict(info, kernel=name, blocks_per_cu=jobs[name].blocks_per_cu,
                   module_sha256=isa[name]["module_sha256"], rounds=rounds, exploratory=rounds==1,
                   grid=json.dumps(geometry(name, n)[0]), trials_us=json.dumps(values),
                   us=median(values), min_us=min(values), max_us=max(values),
                   sd_us=stdev(values) if rounds>1 else None, vs_control=median(ratios),
                   vs_control_min=min(ratios), vs_control_max=max(ratios),
                   delta_us=median(deltas), paired_delta_us=json.dumps(deltas), paired_ratios=json.dumps(ratios),
                   bitwise=True, changed=0, guard_ok=True, nonfinite=0, output_sha256=digest(ref))
        for direction, ab in (("AB", True), ("BA", False)):
            group = [v for s, v in zip(seqs, ratios, strict=True) if (s.index(REF)<s.index(name)) == ab]
            row[direction+"_ratio"] = median(group) if group and name != REF else None
        result.append(row)
    return result


def run(args):
    out, module = args.out.resolve(), args.module.resolve()
    control = (args.control or module.with_name("mmq.hsaco")).resolve()
    pack = (args.pack_module or args.root/"direct/linked/kernels.hsaco").resolve()
    tokens = vector(args.tokens, int)
    names = [REF]+["hcxd_"+s.removeprefix("hcxd_") for s in vector(args.variants)]
    if len(names) != len(set(names)):
        raise ValueError("duplicate variant")
    isa = inspect(control, [REF]) | inspect(pack, [PACK]) | inspect(module, names[1:])
    asset = load(args.root/"unsloth/assets.json")[args.model]
    cases = []
    for role in vector(args.projections):
        if role not in ("attn", "ffn"):
            raise ValueError("use attn or ffn")
        prefix = f"blk.{args.layer}.hc_{role}"
        w, gain = weights(asset, prefix)
        case = dict(model=args.model, tensor=prefix+"_down_inject.weight", k=8192, rows=260,
                    fmt="Q8_0", activation="norm_pack_prompt D4", seed=args.seed,
                    weight_sha256=digest(w), gain_sha256=digest(gain))
        cases.append((case, w, gain))
    plan = dict(args=sys.argv, driver_sha256=sha(Path(__file__)), rounds=args.rounds, repeat=args.repeat,
                control=REF, control_sha256=sha(control), norm_sha256=sha(pack), trial_sha256=sha(module),
                command_model=asset["path"], header_sha256=asset["header_sha256"],
                shapes=[c for c, _, _ in cases], geometry={n: {k: geometry(k,n) for k in names} for n in tokens},
                timing="matrix only, paired median host_us, three subsamples, equal repeated launches",
                exclusions="no inference, no PLE, no prefetch, no HC up or norm cost in matrix comparisons")
    out.mkdir(parents=True)
    (out/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    write(out/"isa.csv", list(isa.values()))
    print(len(cases)*len(tokens), "HC down shapes,", len(names), "arms,", args.rounds, "rounds", flush=True)
    if args.dry_run:
        return
    telemetry = Path(load(args.root/"v35.json")["telemetry"])
    gpu, extra, rows = Device(control), [], []
    stop = threading.Event()
    mon = threading.Thread(target=monitor, args=(stop, telemetry, out), daemon=True)
    mon.start()
    try:
        handles = {REF: gpu.module}
        for path, kernels in ((pack, [PACK]), (module, names[1:])):
            h = P()
            gpu.call("hipModuleLoad", ct.byref(h), os.fsencode(path))
            extra.append(h)
            handles.update(dict.fromkeys(kernels, h))
        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            for info, w, gain in cases:
                for n in tokens:
                    x = stream_input(args.seed, n)
                    try:
                        data = measure(gpu, handles, isa, trace, info, x, w, gain, names, args.rounds, args.repeat)
                        rows.extend(data)
                        print(info["tensor"], n, [(r["kernel"], round(r["vs_control"], 4))
                                                  for r in data], flush=True)
                    finally:
                        gpu.clear()
    finally:
        stop.set()
        mon.join(5)
        try:
            write(out/"summary.csv", rows)
            if (out/"runs.jsonl").is_file():
                write(out/"raw.csv", list(raw_table(out/"runs.jsonl")))
        finally:
            for h in extra:
                gpu.call("hipModuleUnload", h)
            gpu.close()


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--module", required=True, type=Path)
    p.add_argument("--control", type=Path, help="defaults to mmq.hsaco alongside --module")
    p.add_argument("--pack-module", type=Path, help="defaults to direct/linked/kernels.hsaco")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", default="v35-iq3s", choices=("v35-iq3s", "v35-q4"))
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--projections", default="attn", help="attn,ffn")
    p.add_argument("--tokens", default="768,512,473,667", help="actual read_tiled slice sizes")
    p.add_argument("--variants", default=",".join(TILES))
    p.add_argument("--seed", type=int, default=48031)
    p.add_argument("--repeat", type=int, default=16)
    p.add_argument("--dry-run", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--rounds", type=int, default=6)
    g.add_argument("--screen", action="store_const", dest="rounds", const=1)
    a = p.parse_args(argv)
    if a.rounds < 1 or (a.rounds > 1 and a.rounds%2) or a.repeat < 1:
        p.error("use --screen or positive even rounds and positive --repeat")
    return a


if __name__ == "__main__":
    run(arguments())
