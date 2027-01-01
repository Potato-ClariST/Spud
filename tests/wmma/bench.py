"""L0 only. Real, contiguous GGUF projections and deterministic synthetic activations."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import types

import numpy as np

from device import Device, F

# Model alias, projection. For routed tensors use expert 0 only.
SHAPES = [
    ("gs", "blk.0.ffn_gate_exps.weight"), ("gs", "blk.3.ffn_gate_exps.weight"),
    ("gs", "blk.7.ffn_gate_exps.weight"), ("gs", "blk.13.ffn_gate_exps.weight"),
    ("iq4", "blk.0.ffn_gate_exps.weight"), ("q4", "blk.0.ffn_gate_exps.weight"),
    ("gs", "blk.0.ffn_gate_shexp.weight"), ("muse", "blk.0.attn_q.weight"),
    ("muse", "blk.0.ffn_gate.weight"), ("nano", "blk.7.ffn_up_exps.weight"),
    ("nano", "blk.4.ffn_down_exps.weight"), ("nano", "output.weight"),
    ("dflash-Qwen4-35B-A3B-Q4_K_M", "blk.0.ffn_gate.weight"),
    ("dflash-Qwen4-35B-A3B-Q8_0", "blk.0.ffn_gate.weight"),
    ("muse4", "blk.0.attn_k.weight"),
    ("DFlash2-NemoChonk-Nano-95B-A7B-SWIM-S", "blk.0.ffn_down.weight"),
]
KINDS = {"Q8_0": 3, "Q4_K": 4, "IQ4_XS": 7, "IQ3_XXS": 10, "IQ2_S": 11, "IQ3_S": 12, "IQ2_XXS": 20}
SIZES = (1, 4, 16, 128, 512, 2048, 2, 3, 8, 32, 64)
SCALES = {"f16": (1/16, 1), "bf16": (1/16, 1), "fp8": (32, 1), "bf8": (32, 1), "i8": (16, 1)}


def metadata(text):
    result = {}
    for section in re.split(r"(?m)^  - \.args:", text)[1:]:
        fields = dict(re.findall(r"(?m)^    \.([a-z_]+):\s+([\w.]+)", section))
        if "name" in fields:
            result[fields["name"]] = {k: int(v) for k, v in fields.items() if v.isdecimal()}
    return result


def reader(path):
    # Only the standalone NumPy reference decoders, without the model conversion tools.
    m = types.ModuleType("oracle_gguf")
    m.__path__ = [str(path/"gguf")]
    sys.modules[m.__name__] = m
    from oracle_gguf import quants as oracle
    return oracle


def read(asset, tensor, oracle):
    fmt, shape, offset = asset["tensors"][tensor]
    k, r = shape[:2]
    if k % 256 or r % 64 or k*r >= 2**32:
        raise ValueError("unsupported dimensions")
    typ = oracle.GGMLQuantizationType[fmt]
    size, span = oracle.GGML_QUANT_SIZES[typ]
    with open(asset["path"], "rb") as f:
        f.seek(asset["data_start"]+offset)
        w = np.fromfile(f, "u1", r*k//size*span).reshape(r, -1)
    if w.shape[1] != k//size*span:
        raise ValueError("truncated")
    wr = oracle.dequantize(w[:64], typ).astype("f8")
    if wr.shape != (64, k) or not np.isfinite(wr).all():
        raise ValueError("invalid reference")
    return fmt, r, k, w, wr


def error(y, ref):
    y = y.astype("f8")
    bad = int((~np.isfinite(y)).sum())
    if bad:
        return dict(nonfinite=bad)
    d = y-ref
    flat = lambda a: a.reshape(-1)
    norm = np.linalg.norm
    return dict(nonfinite=0, max_abs=float(abs(d).max()), rel_l2=float(norm(d)/norm(ref)),
                cosine=float(flat(y)@flat(ref)/(norm(y)*norm(ref))), checked=y.size)


def sample(gpu, meta, raw, output, r, k, t, w, ref, label, fmt, window=None):
    q = KINDS[fmt]
    x = np.random.default_rng(7799+t).standard_normal((t, k), dtype="f4")
    expected = x[:16].astype("f8") @ ref.T
    src = gpu.upload(x)
    act = gpu.buf(2*x.size) if not window else None
    y = gpu.buf(4*t*r)
    tmp = gpu.buf(2*r*k) if not window else None
    packed = gpu.buf(36*t*(k//32))
    base = dict(shape=label, fmt=fmt, t=t, r=r, k=k, weights=raw.nbytes,
                input_sha256=hashlib.sha256(x).hexdigest(), ref=error(x[:16]@ref.astype("f4").T, expected))
    kernel = gpu.kernel

    def measure(mode, jobs, scratch, check=True):
        # Keep all event readings for diagnosis, including implausible Windows timestamps.
        # The host clock includes submission gaps and a single fence per batch.
        warm = gpu.elapsed(jobs)
        repeat = 16 if warm["host_us"] < 100 else (5 if warm["host_us"] < 500 else 1)
        us = [gpu.elapsed(jobs, repeat) for _ in range(3)]
        med = statistics.median(t["host_us"] for t in us)
        good = all(0 < t["event_us"] <= t["host_us"] for t in us)
        event = statistics.median(t["event_us"] for t in us) if good else None
        launch = jobs[-1]
        row = dict(base, mode=mode, kernels=[j.name for j in jobs], scratch=scratch, observations=us,
                   host_us=med, event_us=event, warm=warm, iterations=repeat, blocks_per_cu=launch.blocks_per_cu,
                   resources=meta.get(launch.name, {}))
        if check:
            out = gpu.download(y, (min(16, t), r))
            row.update(error(out[:, :64], expected))
            row["sampled_row_nonfinite"] = int((~np.isfinite(out)).sum())
            if mode == "window-e4":
                row.update(checked_x=x.size, clipped_x=0, checked_w=ref.size,
                           clipped_w=int(np.count_nonzero(np.abs(ref*64) > 448)))
            if mode.endswith(("-fp8", "-bf8", "-i8")):
                kind = mode.split("-")[-1]
                high = dict(fp8=448, bf8=57344, i8=127)[kind]
                xs, ws = SCALES[kind]
                row["clipped_x"] = int(np.count_nonzero(np.abs(x[:16]*xs) > high))
                row["checked_x"] = x[:16].size
                if not mode.startswith("dynamic"):
                    # Production decoders scale the weights by 256 before encoding.
                    row["clipped_w"] = int(np.count_nonzero(np.abs(ref*(ws*256)) > high))
                    row["checked_w"] = ref.size
            row["tflops_useful"] = 2*r*t*k/(med*1e6)
            row["logical_GB_s"] = (raw.nbytes+4*t*(k+r))/(med*1000) if not mode.startswith("pure") else None
        print(json.dumps(row, allow_nan=False), file=output, flush=True)

    act_grid = ((x.size+2047)//2048, 1)
    mma_grid = (((r//16)*((t+15)//16)+3)//4, 1)
    pack_dot = kernel("pack_dot", (x.size//256, 1), 256, src, packed, k)
    if window:
        if t > 8 or r % 64 or k % 256:
            raise ValueError("invalid window shape")
        mv = kernel(f"window_{q}", (r//4, (t+3)//4), 128, w, packed, y, k, r, t)
        e4 = kernel(f"window_e4_{q}", (r//64, 1), 128, w, packed, y, k, r, t)
        jobs = [("mmvq", mv), ("window-e4", e4)]
        for mode, job in (jobs if window == "forward" else reversed(jobs)):
            measure(mode, [pack_dot, job], 36*t*k//32)
            gpu.check()
        gpu.clear()
        return
    # Bound a single Windows dispatch. MMVQ is used for decode and short verification.
    if t <= 16 or (t <= 128 and r*k <= 4*1024**2):
        mv = kernel(f"window_{q}", (r//4, (t+3)//4), 128, w, packed, y, k, r, t)
        measure("mmvq", [pack_dot, mv], 36*t*k//32)
    for mode, (xs, ws) in SCALES.items():
        size = 2 if mode in ("f16", "bf16") else 1
        scale = F(1/(xs*ws*256))
        a = kernel("act_"+mode, act_grid, 256, src, act, t, k, F(xs))
        b = kernel(f"prep_{q}_{mode}", ((r*k//32+255)//256, 1), 256, w, tmp, r, k, F(ws))
        mm = kernel("mm_"+mode, mma_grid, 128, act, tmp, y, t, r, k, scale)
        if mode == "f16":
            baseline = kernel(f"baseline_{q}", (r//64, (t+511)//512), 256, w, act, y, r, k, t)
            measure("p16", [a, baseline], 2*t*k)
            narrow = kernel(f"narrow_{q}", (r//64, (t+255)//256), 256, w, act, y, r, k, t)
            measure("p16-narrow", [a, narrow], 2*t*k)
        measure("act-"+mode, [a], size*t*k, False)
        measure("prep-"+mode, [b], size*r*k, False)
        measure("pure-"+mode, [mm], size*(r+t)*k)
        measure("repack-"+mode, [a, b, mm], size*(r+t)*k)
        if mode in ("fp8", "f16"):
            for variant in (["reg"] if mode == "f16" else ["reg", "static", "dynamic"]):
                name = f"reg_{q}_{mode}" if variant == "reg" else f"lds_{q}_{variant}"
                run = kernel(name, (r//64, (t+63)//64), 128, w, act, y, r, k, t, F(ws), scale)
                measure(variant+"-"+mode, [a, run], size*t*k)
        gpu.check()
    gpu.clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("gguf_py", type=Path)
    ap.add_argument("--name", default="matrix")
    ap.add_argument("--window", choices=["forward", "reverse"])
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--shapes", type=int, nargs="+", default=range(len(SHAPES)))
    args = ap.parse_args()
    assets = json.loads((args.path.parent/"assets.json").read_text())
    oracle = reader(args.gguf_py)
    notes = metadata((args.path/"quant.notes").read_text())
    if not notes or any(n["wavefront_size"] != 32 for n in notes.values()):
        raise ValueError("verify Wave32 metadata")
    gpu = Device(args.path/"quant.co")
    with (args.path/(args.name+".jsonl")).open("x") as output:
        for i in args.shapes:
            key, tensor = SHAPES[i]
            fmt, r, k, raw, ref = read(assets[key], tensor, oracle)
            print(i, key, tensor, fmt, r, k, hashlib.sha256(raw).hexdigest(), flush=True)
            for t in args.sizes:
                if not 1 <= t <= 2048:
                    raise ValueError("invalid batch")
                if tensor == "output.weight" and t > 16:
                    continue
                sample(gpu, notes, raw, output, r, k, t, gpu.upload(raw), ref, i, fmt, args.window)
    gpu.close()


if __name__ == "__main__":
    main()
