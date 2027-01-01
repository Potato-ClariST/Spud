"""Nano norm_rows. --stages weighted_pair times two stock reads vs a fused pair."""
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"pipeline"))
from q5_bench import Arm, bind, check_output, digest, emit, orders, raw_table, summary
from q4 import sensors

K = 3072
CONTROL = "norm_rows"
NAMES = ("normx_mix", "normx_mix_nt", "normx_mix_vec")
PAIRED = ("normx_mix_dual", "normx_mix_dual_nt")


def read_weights(asset, pairs):
    path = Path(asset["path"])
    if path.stat().st_size != asset["size"]:
        raise ValueError("Nano size changed")
    with path.open("rb") as f:
        start = asset["data_start"]
        if digest(f.read(start)) != asset["header_sha256"]:
            raise ValueError("Nano header changed")

        def tensor(name, size):
            fmt, shape, off = asset["tensors"][name]
            if (fmt, shape) != ("F32", [size]) or off < 0:
                raise ValueError(name)
            f.seek(start+off)
            v = np.fromfile(f, "<f4", size)
            if v.size != size or not np.isfinite(v).all():
                raise ValueError("invalid "+name)
            return v

        eps = np.float32(asset["meta"]["nemochonk.attention.layer_norm_rms_epsilon"])
        return [(tensor(w, 3), tensor(g, K)) for w, g in pairs], eps


def reference(x, weights, gain, eps):
    # Original separate FP32 multiplies/adds, then ordered FP64 squares.
    v = (weights[0]*x[:, 0] + weights[1]*x[:, 1]) + weights[2]*x[:, 2]
    s = np.zeros((len(x), 256), dtype="<f8")
    for col in range(0, K, 256):
        y = v[:, col:col+256].astype("<f8")
        s += y*y

    def xor_sum(a):
        for i in (16, 8, 4, 2, 1):
            a = a + a[..., np.arange(32) ^ i]
        return a[..., 0]

    totals = xor_sum(s.reshape(-1, 8, 32))
    value = xor_sum(np.pad(totals, ((0, 0), (0, 24)))).astype("<f4")/np.float32(K)+eps
    inv = np.float32(1.)/np.sqrt(value.astype("<f8")).astype("<f4")
    return (v*inv[:, None])*gain


def measure(gpu, kernel, args, t, pairs, eps, plans, isa, trace):
    rng = np.random.Generator(np.random.PCG64([args.seed, t]))
    x = rng.standard_normal((t, 3, K), dtype=np.float32)
    x[0, :, :32] = -0.
    samples = np.unique([0, t//2, t-1])
    want = [reference(x[samples], w, g, eps).view("<u4") for w, g in pairs]
    gx = gpu.upload(x)
    gw, gg = zip(*[(gpu.upload(w), gpu.upload(g)) for w, g in pairs])
    outputs = [gpu.buf(t*K*4) for _ in pairs]
    from device import P, N
    jobs, sequences = {}, {}
    bits = int(eps.view("<u4"))
    for mode, arm in plans.items():
        if arm.kernel in PAIRED:
            ops = [kernel(arm, (t, 1), gx, *gg, *gw, *outputs, K, K, bits)]
        else:
            ops = [kernel(arm, (t, 1), gx, g, P(), y, K, K, 0, bits, 0, 0, w)
                   for g, w, y in zip(gg, gw, outputs, strict=True)]
        sequences[mode] = ops
        jobs[mode] = arm, ops[0]
    info = dict(t=t, k=K, model="nano", control=CONTROL, input_sha256=digest(x), gpu=gpu.name,
                gain_sha256=[digest(g) for _, g in pairs], weights_sha256=[digest(w) for w, _ in pairs],
                cpu_checked=int(len(samples))*K*len(pairs), outputs=len(pairs))
    ref = None
    hashes = {}
    rounds = {m: [] for m in jobs}
    for i, sequence in enumerate([tuple(plans), *orders(plans, args.rounds)]):
        for j, mode in enumerate(sequence):
            arm, ops = plans[mode], sequences[mode]
            record = dict(info, kernel=arm.kernel, mode=mode, launches=len(ops), round=i, position=j, sequence=sequence,
                          phase="paired" if i else "validation", start_unix=time.time())
            try:
                for y in outputs:
                    gpu.call("hipMemset", y, 255, N(t*K*4))
                timing = gpu.elapsed(ops)
                if i:
                    times = [gpu.elapsed(ops, args.repeat) for _ in range(3)]
                    if not all(0 < item["host_us"] < float("inf") for item in times):
                        raise ValueError("invalid host timing")
                    timing = dict(warm=timing, repeat=args.repeat, times=times,
                                  host_us=median(item["host_us"] for item in times))
                    rounds[mode].append(timing)
                record.update(timing=timing, end_unix=time.time())
                gpu.check()
                got = [gpu.download(y, (t, K), np.uint32) for y in outputs]
                for idx, data in enumerate(got):
                    check_output(data, ref[idx] if ref is not None else None)
                if ref is None:
                    for data, expected in zip(got, want, strict=True):
                        check_output(data[samples], expected)
                    ref = got
                    hashes["fp"] = [digest(a) for a in got]
                hashes[mode] = hashes["fp"]
                emit(trace, **record, guard_ok=True, bitwise=True, output_sha256=hashes[mode], status="recorded")
            except Exception as exc:
                emit(trace, **record, status="failed", error=str(exc))
                raise
    immutable = [(gx, x)] + [(d, a) for i, pair in enumerate(pairs) for d, a in zip((gw[i], gg[i]), pair)]
    for addr, a in immutable:
        if digest(gpu.download(addr, a.shape)) != digest(a):
            raise ValueError("read-only input changed")
    gpu.clear()
    return summary({args.stages: rounds}, info, jobs, isa, [args.stages], hashes)


def run(trial, args):
    control, module = args.control.resolve(), args.module.resolve()
    dual = args.stages == "weighted_pair"
    allowed = PAIRED if dual else NAMES
    names = trial.sequence(args.variants) if args.variants else allowed
    tokens = trial.sequence(args.tokens, int)
    if (not all(1 <= t <= 8192 for t in tokens) or set(names)-set(allowed) or args.seed < 0
            or not 1 <= args.repeat <= 8 or args.rounds < 1 or (args.rounds > 1 and args.rounds % 2)):
        raise ValueError("bad weighted experiment")
    trial.NORM = CONTROL
    trial.ABI[CONTROL] = [trial.PTR]*4 + [trial.U32]*6 + [trial.PTR]
    abis, isa = {}, {}
    for path, symbols in ((control, [CONTROL]), (module, names)):
        if path == module and dual:
            trial.ABI[CONTROL] = [trial.PTR]*7 + [trial.U32]*3
        abis[path], records = trial.inspect(path, symbols)
        for row in records:
            isa[path, row["kernel"]] = dict(row, spill=row["spills"])
    asm = module.with_suffix(".isa").read_text(encoding="utf8")
    for name in names:
        body = asm.split("<"+name+">:", 1)[1].split("\n\n", 1)[0]
        adds = body.count("v_dual_add_f32")+body.count("v_add_f32")
        # Twelve triples require 24 standalone additions, plus epsilon.
        if adds < (50 if dual else 25):
            raise ValueError(f"review weighted contraction in {name}: only {adds} float additions")
        isa[module, name]["add_f32"] = adds
    plans = {"fp": Arm(control, CONTROL, (1, 1, 256)),
             **{name: Arm(module, name, (1, 1, 256)) for name in names}}
    asset = trial.load(args.root/"assets.json")["nano"]
    layer = 3 if dual else 0
    tensors = [(f"blk.{layer}.hc_attn_read.weight", f"blk.{layer}.attn_norm.weight")]
    if dual:
        tensors.append(("blk.3.hc_moe_read.weight", "blk.3.ffn_pre_exp_norm.weight"))
    pairs, eps = read_weights(asset, tensors)
    out = args.out.resolve()
    out.mkdir(parents=True)
    trial.write(out/"isa.csv", list(isa.values()))
    trial.save(out/"plan.json", dict(command=sys.argv, module=str(module), control=str(control),
               driver_sha256=trial.sha(__file__), harness_sha256=trial.sha(trial.__file__),
               tokens=tokens, variants=names, rounds=args.rounds, seed=args.seed, repeat=args.repeat,
               path=asset["path"], header_sha256=asset["header_sha256"], epsilon=float(eps),
               tensors=tensors, control_launches=len(pairs), candidate_launches=1,
               layout="three interleaved FP32 streams, 3072 columns, pitch 3072, weighted sum",
               dry_run=args.dry_run, primary="paired host_us per complete operation, median of three blocks",
               validity="full bitwise output, FP64 CPU sample, immutable inputs and 256-byte guards"))
    if args.dry_run:
        return
    gpu = trial.RoutedDevice(control)
    handles, records = {}, []
    try:
        kernel = bind(gpu, control, abis, handles)
        with sensors(trial.load(args.root/"v35.json"), out), (out/"runs.jsonl").open("x") as trace:
            for t in tokens:
                rows = measure(gpu, kernel, args, t, pairs, eps, plans, isa, trace)
                records.extend(rows)
                print(t, [(r["kernel"], round(r["vs_fp"], 3)) for r in rows], flush=True)
    finally:
        try:
            trial.write(out/"summary.csv", records)
            if (out/"runs.jsonl").is_file():
                trial.write(out/"raw.csv", list(raw_table(out/"runs.jsonl")))
        finally:
            for path, handle in handles.items():
                if path != control:
                    gpu.call("hipModuleUnload", handle)
            gpu.close()
