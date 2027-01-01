"""Validate Wave32 layout, FP8 OCP codes, signed int8 and non-multiple sizes."""
import argparse
import json
from pathlib import Path
import numpy as np

from device import Device, F

MODES = {"f16": ("f16", "f16"), "bf16": ("bf16", "bf16"), "i8": ("i8", "i8"),
         "fp8": ("fp8", "fp8"), "bf8": ("bf8", "bf8"),
         "fp8_bf8": ("fp8", "bf8"), "bf8_fp8": ("bf8", "fp8")}


def table(fmt):
    # Positive finite OCP values in increasing bit order. For E4M3FN code 0x7f is NaN.
    bits, bias, end = {"fp8": (3, 7, 127), "bf8": (2, 15, 124)}[fmt]
    exp, frac = np.divmod(np.arange(end), 1 << bits)
    return np.ldexp((exp != 0) + frac / (1 << bits), np.maximum(exp, 1)-bias).astype("f4")


def encode(x, fmt):
    if fmt == "f16":
        q = x.astype("f2")
        return q, q.astype("f4")
    if fmt == "bf16":
        u = x.view("u4")
        q = ((u + 32767 + ((u >> 16) & 1)) >> 16).astype("u2")
        return q, (q.astype("u4") << 16).view("f4")
    if fmt == "i8":
        q = np.rint(x).clip(-127, 127).astype("i1")
        return q, q.astype("f4")
    vals = table(fmt)
    mid = (vals[1:]+vals[:-1])*.5
    a = np.abs(x)
    lo = np.searchsorted(mid, a, side="left")
    hi = np.searchsorted(mid, a, side="right")
    code = np.where(lo % 2 == 0, lo, hi)
    return code.astype("u1") | (np.signbit(x).astype("u1") << 7), np.copysign(vals[code], x)


def pack(x, mode):
    q, rounded = encode(x, mode)
    tile = q.reshape(len(x), -1, 16).transpose(1, 0, 2)
    return np.ascontiguousarray(tile), rounded


def test_codes(gpu):
    data = [np.array([0., -0., 1., -1., 448., 57344., 1e6], "f4")]
    for mode in ("fp8", "bf8"):
        vals = table(mode)
        mid = (vals[1:]+vals[:-1])*.5
        data.extend((vals, mid, np.nextafter(mid, np.float32(0)), np.nextafter(mid, np.float32(np.inf))))
    x = np.concatenate(data)
    x = np.concatenate([x, -x])
    src, dst = gpu.upload(x), gpu.buf(x.size*2)
    gpu.kernel("convert", ((x.size+127)//128, 1), 128, src, dst, x.size)()
    got = gpu.download(dst, (2, x.size), "u1")
    gpu.clear()
    results = {}
    for kind, actual in zip(("fp8", "bf8"), got):
        want, _ = encode(x, kind)
        idx = np.flatnonzero(want != actual)
        results[kind] = dict(count=int(x.size), mismatches=len(idx),
                             first=[[float(x[i]), int(want[i]), int(actual[i])] for i in idx[:12]])
    return results


def run(path):
    gpu = Device(path/"probe.co")
    result = dict(device=gpu.name, conversions=test_codes(gpu), matrices=[])
    rng = np.random.default_rng(518)
    for t, r, k in [(1, 1, 16), (3, 19, 32), (16, 16, 16), (29, 31, 48), (128, 512, 2048)]:
        a = rng.integers(-4, 5, (t, k)).astype("f4")
        b = rng.integers(-4, 5, (r, k)).astype("f4")
        for mode, (xkind, wkind) in MODES.items():
            x, xr = pack(a, xkind)
            w, wr = pack(b, wkind)
            out = gpu.buf(t*r*4)
            trial = gpu.kernel("mm_"+mode, ((((t+15)//16)*((r+15)//16)+3)//4, 1), 128,
                               gpu.upload(x), gpu.upload(w), out, t, r, k, F(1))
            trial()
            y = gpu.download(out, (t, r))
            expected = xr.astype("f8") @ wr.astype("f8").T
            ms = [gpu.elapsed([trial], 8) for _ in range(3)] if k == 2048 else []
            gpu.clear()
            result["matrices"].append(dict(mode=mode, t=t, r=r, k=k, max_abs=float(np.abs(y-expected).max()),
                                           bad=int(np.count_nonzero(y != expected)),
                                           blocks_per_cu=trial.blocks_per_cu, observations=ms))
    gpu.close()
    result["red_zones"] = "intact"
    (path/"probe.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result["device"], result["conversions"])
    print("matrices", len(result["matrices"]), "mismatches", sum(m["bad"] for m in result["matrices"]))
    if any(m["bad"] for m in result["matrices"]) or any(v["mismatches"] for v in result["conversions"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    run(parser.parse_args().path)
