"""Measure native GGUF integer code products, without repacking or calibrating the weights."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics

import numpy as np

from bench import KINDS, SHAPES, SIZES, Device, error, metadata, read, reader
from device import N
from report import write


def e4_int(x):
    """E4M3 round-to-nearest-even on integer magnitudes through 128 only."""
    x = np.asarray(x, dtype=np.float64)
    if not np.all((np.abs(x) <= 128) & (x == np.rint(x))):
        raise ValueError("expected raw signed byte codes")
    step = 2.**np.maximum(0, np.floor(np.log2(np.maximum(1., abs(x))))-3)
    return np.rint(x/step)*step


def check_split():
    x = np.arange(-128, 128, dtype=np.int32)
    hi = (x+8) >> 4
    lo = x-16*hi
    for term in [hi, lo, hi+lo]:
        if not np.array_equal(e4_int(term), term):
            raise ValueError("inexact split")
    ll, hh, both = [np.outer(e4_int(v), e4_int(v)) for v in (lo, hi, lo+hi)]
    if not np.array_equal(ll+16*(both-ll-hh)+256*hh, np.outer(x, x)):
        raise ValueError("inexact recombination")


def inspect(folder):
    asm = (folder/"codes.isa").read_text()
    meta = metadata((folder/"codes.notes").read_text())
    rows = []
    for name, m in sorted(meta.items()):
        if not name.startswith(("code_", "window_")):
            continue
        body = asm.split("<"+name+">:", 1)[1].split("\n\n", 1)[0]
        i8 = body.count("v_wmma_i32_16x16x16_iu8")
        fp8 = body.count("v_wmma_f32_16x16x16_fp8_fp8")
        spill = m["vgpr_spill_count"] + m["sgpr_spill_count"]
        if name.startswith("code_"):
            want = i8 if name.startswith(("code_i8_", "code_ds_")) else fp8
            if not want or spill or m["private_segment_fixed_size"] or m["wavefront_size"] != 32:
                raise ValueError(f"unexpected codegen {name}")
        rows.append(dict(name=name, i8=i8, fp8=fp8, cvt_pk=body.count("v_cvt_pk_fp8"),
                         dot4=len(re.findall("v_(?:s|u|su)?dot4", body)), spills=spill,
                         vgpr=m["vgpr_count"], sgpr=m["sgpr_count"], lds=m["group_segment_fixed_size"],
                         private=m["private_segment_fixed_size"], wave=m["wavefront_size"]))
    if sum(s["name"].startswith("code_") for s in rows) != 36:
        raise ValueError("missing code paths")
    write(folder/"codes-isa.csv", rows)
    return {r["name"]: r for r in rows}


def weight_sample(gpu, label, q, raw, ref):
    size = ref.size
    w = gpu.upload(raw[:64])
    codes = gpu.buf(size)
    ds = gpu.buf(size//2)
    ms = gpu.buf(size//2)
    unpack = gpu.kernel(f"observe_{q}", (size//2048, 1), 256, w, codes, ds, ms, ref.shape[1])
    gpu.elapsed([unpack])
    gpu.check()
    c = gpu.download(codes, ref.shape, np.int8).astype("f8")
    d, m = [gpu.download(x, (64, ref.shape[1]//8)).astype("f8").repeat(8, axis=1) for x in (ds, ms)]
    decoded = c*d+m
    diff = np.max(abs(decoded-ref))
    if not np.isfinite(diff) or not np.allclose(decoded, ref, rtol=2e-6, atol=1e-7):
        raise ValueError(f"shape {label} GGUF decoder drift {diff}")
    rounded = e4_int(c)
    if q in (4, 5, 12, 23) and not np.array_equal(rounded, c):
        raise ValueError("unexpected non-representable one-part weight")
    stats = dict(checked_weights=size, weight_max_abs=float(diff), weight_code_abs_max=int(abs(c).max()),
                 weight_e4_changed=int((rounded != c).sum()),
                 offset_nonzero=int(np.count_nonzero(m)))
    gpu.clear()
    return stats, decoded, rounded*d+m, m


def activation_sample(x, packed, reference256=False):
    d = packed[:, :, :2].copy().view("<f2").astype("f8")
    s = packed[:, :, 2:4].copy().view("<f2").astype("f8")
    q = packed[:, :, 4:].view("i1").astype("f8")
    v = x.reshape(*q.shape)
    if reference256:
        peak = abs(x.reshape(len(x),-1,256)).max(axis=-1, keepdims=True).repeat(8,axis=1)
        inv = np.divide(np.float32(127), peak, where=peak != 0, out=np.zeros_like(peak))
        ref_d = np.divide(np.float32(1), inv, where=inv != 0, out=np.zeros_like(inv))
        rounded = np.rint(v*inv).astype("f8")
    else:
        ref_d = abs(v).max(axis=-1, keepdims=True)/np.float32(127)
        div = np.divide(v, ref_d, where=ref_d != 0, out=np.zeros_like(v)).astype("f8")
        rounded = np.copysign(np.floor(abs(div)+.5), div)
    matches = int(np.count_nonzero(rounded != q))
    ds_match = np.array_equal(ref_d.astype("<f2"), d)
    # The gfx1201 pack_dot ISA uses v_fma_mixhi_f16 with a zero addend.
    # The product of a float32 and a 12-bit integer fits in float64. Round
    # it directly to half, avoiding an artificial intermediate FP32 tie.
    total = rounded.sum(axis=-1, keepdims=True)
    ref_s = (ref_d.astype("f8")*total).astype("<f2")
    double_rounded = (ref_d*total.astype("f4")).astype("<f2")
    sum_match = np.array_equal(ref_s, s)
    if matches or not ds_match or not sum_match:
        raise ValueError(f"Q8_1 bytes differ from oracle: {matches}, {ds_match}, {sum_match}")
    direct = (q*d).reshape(x.shape)
    reduced = (e4_int(q)*d).reshape(x.shape)
    stats = dict(checked_activation=x.size, activation_code_mismatch=matches,
                 sum_double_round_changes=int(np.count_nonzero(ref_s != double_rounded)),
                 activation_e4_changed=int(np.count_nonzero(reduced != direct)),
                 activation_code_abs_max=int(abs(q).max()), activation_q8_rel_l2=error(direct, x)["rel_l2"])
    return stats, direct, reduced, s[:, :, 0]


def time_block(gpu, jobs):
    warm = gpu.elapsed(jobs)
    repeat = 16 if warm["host_us"] < 130 else 4 if warm["host_us"] < 500 else 1
    times = [gpu.elapsed(jobs, repeat) for _ in range(3)]
    event = (statistics.median(v["event_us"] for v in times)
             if all(0 < v["event_us"] <= v["host_us"] for v in times) else None)
    return dict(warm=warm, repeat=repeat, times=times,
                host_us=statistics.median(v["host_us"] for v in times), event_us=event)


def evaluate(gpu, info, p, raw, decoded, rounded, offsets, ref, t, reverse, out):
    i, r, k, q = p["shape"], p["r"], p["k"], KINDS[p["fmt"]]
    rng = np.random.default_rng(7799+t)
    source = rng.standard_normal((t, k), dtype="f4")
    w, x = gpu.upload(raw), gpu.upload(source)
    packed, y = gpu.buf(36*t*k//32), gpu.buf(4*t*r)
    pack = gpu.kernel("pack_dot", (t*k//256, 1), 256, x, packed, k)
    pack_times = time_block(gpu, [pack])
    sample = min(16, t)
    ax, exact_x, reduced_x, stored_sum = activation_sample(source[:sample],
        gpu.download(packed, (sample, k//32, 36), np.uint8))
    base = exact_x @ decoded.T
    base_f32 = exact_x.astype("f4") @ decoded.astype("f4").T
    original = source[:sample].astype("f8") @ ref.T
    refs = {"x": reduced_x @ decoded.T, "w": exact_x @ rounded.T, "both": reduced_x @ rounded.T}
    jobs = ["i8", "e4"]
    if q == 4:
        jobs.append("ds")
        # ds.y was rounded after multiplying by the original FP32 scale.
        # Recomputing it from the stored FP16 ds.x is observably different.
        refs["ds"] = (exact_x @ (decoded-offsets).T + stored_sum @ offsets[:, ::32].T)
    if t <= 16 or (t <= 128 and r*k <= 4*1024**2):
        jobs.insert(0, "mmvq")
    if t in (1, 3, 4, 8, 16, 128):
        jobs.extend(["x", "w", "both"])
    records, observed = [], {}
    for mode in (reversed(jobs) if reverse else jobs):
        mv = mode == "mmvq"
        name = f"window_{q}" if mv else f"code_{mode}_{q}"
        grid = (r//4, (t+3)//4) if mv else (r//64, (t+15)//16)
        job = gpu.kernel(name, grid, 128, w, packed, y, k, r, t)
        gpu.call("hipMemset", y, 255, N(t*r*4))
        solo = time_block(gpu, [job])
        full = time_block(gpu, [pack, job])
        gpu.check()
        values = gpu.download(y, (t, r))
        nonfinite = int(np.count_nonzero(~np.isfinite(values)))
        if nonfinite:
            raise ValueError(f"non-finite or unwritten output {i} {t} {name}: {nonfinite}")
        sub = values[:sample, :64].copy()
        observed[mode] = sub
        # The Q4 offset always uses the original Q8 sum, even in the two
        # diagnostic lanes that deliberately round X. Correct their oracle.
        reference = refs.get(mode, base)
        if q == 4 and mode in ("x", "both"):
            reference = reference + (exact_x-reduced_x) @ offsets.T
        d = error(sub, base)
        row = dict(p, **ax, mode=mode, t=t, input_sha256=hashlib.sha256(source).hexdigest(),
                   checked_outputs=t*r, nonfinite=nonfinite, max_abs_q8=d["max_abs"],
                   rel_l2_q8=d["rel_l2"], cosine_q8=d["cosine"], checked=d["checked"],
                   rel_l2_original=error(sub, original)["rel_l2"],
                   q8_fp32_l2=error(base_f32, base)["rel_l2"],
                   oracle_l2=error(sub, reference)["rel_l2"] if reference is not None else None,
                   q8_only_l2=error(base, original)["rel_l2"], scratch_bytes=36*t*k//32,
                   blocks_per_cu=job.blocks_per_cu, resource=info[name], pack=pack_times, solo=solo, full=full,
                   logical_gb_s=(raw.nbytes+4*t*(k+r))/(full["host_us"]*1000))
        records.append(row)
    for row in records:
        row["different_from_int8"] = int(np.count_nonzero(observed[row["mode"]] != observed["i8"]))
        row["int8_vs_exact_e4"] = error(observed["e4"], observed["i8"])["rel_l2"]
        print(json.dumps(row, allow_nan=False), file=out, flush=True)
    gpu.clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--gguf-py", type=Path)
    ap.add_argument("--name", default="forward")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--isa-only", action="store_true")
    ap.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    ap.add_argument("--shapes", nargs="+", type=int, default=range(len(SHAPES)))
    args = ap.parse_args()
    folder = args.folder
    check_split()
    info = inspect(folder)
    if args.isa_only:
        return
    assets = json.loads((folder.parent/"assets.json").read_text())
    oracle = reader(args.gguf_py)
    gpu = Device(folder/"codes.co")
    try:
        with (folder/(args.name+".jsonl")).open("x", encoding="utf8") as out:
            for i in (reversed(args.shapes) if args.reverse else args.shapes):
                key, tensor = SHAPES[i]
                fmt, r, k, raw, ref = read(assets[key], tensor, oracle)
                stats, decoded, rounded, offsets = weight_sample(gpu, i, KINDS[fmt], raw, ref)
                p = dict(stats, model=key, shape=i, fmt=fmt, r=r, k=k, tensor=tensor,
                         weight_sha256=hashlib.sha256(raw).hexdigest())
                print(i, fmt, r, k, flush=True)
                for t in (reversed(args.sizes) if args.reverse else args.sizes):
                    if t < 1 or t > 2048:
                        raise ValueError("out-of-range T")
                    if tensor == "output.weight" and t > 16:
                        continue
                    evaluate(gpu, info, p, raw, decoded, rounded, offsets, ref, t, args.reverse, out)
    finally:
        gpu.close()


if __name__ == "__main__":
    main()
