"""Two alternating expert slots. Compare copy, resident compute, serial and overlapped service."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np

from bench import Device, F, KINDS, SHAPES, error, read, reader
from device import N, P, PTR


def experiment(gpu, asset, name, shape, oracle, t, output):
    fmt, r, k, w, ref = read(asset, name, oracle)
    if asset["tensors"][name][1][2] < 2:
        raise ValueError("Need two distinct experts")
    with open(asset["path"], "rb") as f:
        f.seek(asset["data_start"] + asset["tensors"][name][2] + w.nbytes)
        other = np.fromfile(f, dtype="u1", count=w.size).reshape(w.shape)
    if np.array_equal(w, other):
        raise ValueError("Expected distinct experts")
    second = oracle.dequantize(other[:64], oracle.GGMLQuantizationType[fmt]).astype("f8")
    rng = np.random.default_rng(7000+t)
    x = rng.standard_normal((t, k), dtype="f4")
    expected = [x[:16].astype("f8") @ b.T for b in (ref, second)]
    src = gpu.upload(x)
    act = gpu.buf(2*x.nbytes//4)
    slots = [gpu.buf(w.nbytes) for _ in range(2)]
    out = [gpu.buf(4*t*r) for _ in range(2)]
    hosts = [P(), P()]
    ready, done = [[P(), P()] for _ in range(2)]
    stream = P()
    call = gpu.call
    call("hipStreamCreate", PTR(stream))
    for h, raw in zip(hosts, (w, other)):
        call("hipHostMalloc", PTR(h), N(raw.nbytes), 0)
        ct.memmove(h, raw.ctypes.data, raw.nbytes)
    for ev in (*ready, *done):
        call("hipEventCreateWithFlags", PTR(ev), 2)  # hipEventDisableTiming

    for mode in ("f16", "fp8"):
        xs = 32 if mode == "fp8" else 1/16
        gpu.kernel("act_"+mode, ((x.size+2047)//2048, 1), 256, src, act, t, k, F(xs))()
        def project(i):
            args = slots[i], act, out[i], r, k, t
            if mode == "fp8":
                return gpu.kernel(f"lds_{KINDS[fmt]}_static", (r//64, (t+63)//64), 128,
                                  *args, F(1), F(1/(xs*256)))
            return gpu.kernel(f"narrow_{KINDS[fmt]}", (r//64, (t+255)//256), 256, *args)
        jobs = [project(0), project(1)]
        call("hipDeviceSynchronize")

        def batch(scenario, count):
            copy = stream if scenario == "overlap" else gpu.stream
            start = time.perf_counter_ns()
            for step in range(count):
                i = step%2
                if scenario == "overlap" and step >= 2:
                    call("hipStreamWaitEvent", copy, done[i], 0)
                if scenario != "resident":
                    call("hipMemcpyAsync", slots[i], hosts[i], N(w.nbytes), 1, copy)
                if scenario == "overlap":
                    call("hipEventRecord", ready[i], copy)
                    call("hipStreamWaitEvent", gpu.stream, ready[i], 0)
                if scenario != "copy":
                    jobs[i]()
                if scenario == "overlap":
                    call("hipEventRecord", done[i], gpu.stream)
            call("hipStreamSynchronize", gpu.stream)
            return (time.perf_counter_ns()-start)/1e3/count

        batch("serial", 4)
        for j in range(4):
            order = ["copy", "resident", "serial", "overlap"]
            if j%2:
                order.reverse()
            for scenario in order:
                dt = batch(scenario, 64)
                errs = []
                if scenario != "copy":
                    for i in range(2):
                        y = gpu.download(out[i], (min(16, t), r))[:, :64]
                        errs.append(error(y, expected[i]))
                row = dict(shape=shape, fmt=fmt, mode=mode, r=r, k=k, t=t, scenario=scenario,
                           order=j, calls=64, us=dt, transfer_bytes=w.nbytes if scenario != "resident" else 0,
                           measured_copy_gb_s=w.nbytes/(dt*1000) if scenario == "copy" else None,
                           staging_bytes=2*w.nbytes, errors=errs)
                print(json.dumps(row, allow_nan=False), file=output, flush=True)
        gpu.check()
    for ev in (*ready, *done):
        call("hipEventDestroy", ev)
    call("hipStreamDestroy", stream)
    for h in hosts:
        call("hipHostFree", h)
    gpu.clear()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("gguf_py", type=Path)
    args = ap.parse_args()
    oracle = reader(args.gguf_py)
    gpu = Device(args.path/"quant.co")
    assets = json.loads((args.path.parent/"assets.json").read_text())
    with (args.path/"overlap.jsonl").open("x") as output:
        for shape in (2, 3, 4, 9, 10):
            key, name = SHAPES[shape]
            for t in (16, 128, 512):
                experiment(gpu, assets[key], name, shape, oracle, t, output)
                print(shape, name, t, flush=True)
    gpu.close()


if __name__ == "__main__":
    main()
