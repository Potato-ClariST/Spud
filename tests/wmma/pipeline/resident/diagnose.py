"""Capture a failed resident slab for offline, untimed comparisons only."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path

import numpy as np

import weave
from weave import b


def main(root, folder, out):
    out.mkdir(parents=True)
    linked, abi, refs, asset = b.inputs(root)
    weave.ORDERS = ("exact", "lean", "packed", "packed_lean")
    mods, other, rows = weave.inspect(folder / "module")
    abi.update(other)
    path, layer, split = next(b.cases(root))
    info, _, x, slabs, inv, weights, _ = b.capture(
        path, layer, split, b.reader(Path("F:/AI/llama.cpp/gguf-py")), asset, refs)
    assert info["t"] == 473 and layer == 0
    gpu = b.RoutedDevice(root / "direct/linked/kernels.hsaco")
    handles = []
    try:
        for file in (linked, *mods):
            h = b.P()
            gpu.call("hipModuleLoad", ct.byref(h), os.fsencode(file))
            handles.append(h)
        gpu.abi.update(abi)
        jobs, outputs = weave.prepare(gpu, handles, info, x, slabs[:1], inv, weights,
                                     {r["kernel"]: r for r in rows})
        dest, n = outputs[0]
        reference = None
        details = []
        for name in ("int8", "inline", *weave.ORDERS):
            gpu.call("hipMemset", dest, 255, b.N(n*1024))
            gpu.elapsed(jobs[name])
            gpu.check()
            y = gpu.download(dest, (8, n, 64), np.float16)
            if reference is None:
                ref = b.read(root / "pipeline/resident/slabs.csv")[0]
                if b.digest_bytes(y) != ref["int8_sha256"]:
                    raise ValueError("wrong baseline")
                reference = y
            changed = y.view("<u2") != reference.view("<u2")
            counts = changed.sum(axis=(0, 2))
            d = dict(name=name, sha=b.digest_bytes(y), nonfinite=int((~np.isfinite(y)).sum()),
                     changed=int(changed.sum()), bad_pairs=int((counts > 0).sum()),
                     by_panel=[sum(int(counts[j:j+k].sum()) for _, j, k in slabs[0][0].astype(int)
                                   if (k+15)//16 == p) for p in range(1, 5)])
            details.append(d)
            print(d, flush=True)
            np.save(out / (name+".npy"), y)
        (out / "diff.json").write_text(json.dumps(dict(module=b.sha(mods[1]), info=info, results=details)))
    finally:
        for h in handles:
            gpu.call("hipModuleUnload", h)
        gpu.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--module", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    main(args.root.resolve(), args.module.resolve(), args.out.resolve())
