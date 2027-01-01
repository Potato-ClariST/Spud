"""Compare all final vocabulary rows with stock llama-perplexity 60623daf3.

The stock file stores normalized scores as u16 with a 16-nat dynamic range.
Compare like for like, and use the CLI's cumulative PPL for the exact mask's
unclipped NLL. Never treat a saturated target as an exact log probability.
"""
import argparse
import csv
import json
import math
import re
import struct
from pathlib import Path

import numpy as np


def stock(path):
    with path.open("rb") as f:
        magic, n, vocab, chunks = struct.unpack("<8sIII", f.read(20))
        if magic != b"_logits_" or n != 512 or not 1 <= chunks <= 128:
            raise ValueError("expected 512-position stock windows")
        tokens = np.fromfile(f, "<u4", chunks*n).reshape(chunks, n)
        stride = (vocab+1)//2*2+4
        count = chunks*(n//2-1)
        if path.stat().st_size != f.tell()+2*count*stride or tokens.max() >= vocab:
            raise ValueError("invalid stock extent or IDs")
        data = np.memmap(path, "<u2", mode="r", offset=f.tell(), shape=(count, stride))
    return tokens, data, vocab


def compare(saved, log, ids, candidates, output):
    tokens, data, vocab = stock(saved)
    if tokens.ravel().tolist() != json.loads(ids.read_bytes()):
        raise ValueError("Spud and stock used different input IDs")
    chunks, n = tokens.shape
    first = n//2
    scored = first-1
    results = re.findall(r"\[(\d+)\]([0-9]+\.[0-9]+),", log.read_text(encoding="utf8"))
    if [int(i) for i, _ in results] != list(range(1, chunks+1)):
        raise ValueError("missing cumulative stock PPL")
    cumulative = [0.] + [int(i)*math.log(float(p)) for i, p in results]
    raw = {}
    for path in candidates:
        if path.stat().st_size != len(data)*vocab*4 or path.stem in raw:
            raise ValueError("unexpected FP32 score extent or duplicate label")
        raw[path.stem] = np.memmap(path, mode="r", dtype="<f4", shape=(len(data), vocab))
    records = []
    for index, block in enumerate(data):
        chunk, offset = divmod(index, scored)
        pos = first+offset
        target = tokens[chunk, pos+1]
        scale, floor = block[:4].view("<f4").astype(np.float64)
        codes = block[4:4+vocab]
        lp = codes.astype(np.float64)*scale+floor
        if not np.isfinite(lp).all() or lp.max() > 1e-4 or scale <= 0:
            raise ValueError("bad stock row")
        item = dict(chunk=chunk, position=pos, clipped=int(codes[target] == 0),
                    stock_clipped_nll=-lp[target])
        for label, matrix in raw.items():
            x = matrix[index].astype(np.float64)
            if not np.isfinite(x).all():
                raise ValueError("nonfinite candidate logits")
            shifted = x-x.max()
            z = np.log(np.exp(shifted).sum())
            delta = np.maximum(shifted, -16.)-z-lp
            item[label+"_nll"] = z-shifted[target]
            item[label+"_clipped_delta"] = -delta[target]
            item[label+"_top1"] = int(codes[x.argmax()] == codes.max())
            item[label+"_rms"] = np.sqrt(np.mean(delta*delta))
            item[label+"_max"] = np.abs(delta).max()
        records.append(item)
    with output.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: round(float(v), 8) if isinstance(v, float) else v
                             for k, v in row.items()})
    report = []
    for j in range(chunks):
        rows = records[j*scored:(j+1)*scored]
        def mean(key):
            return math.fsum(x[key] for x in rows)/scored

        nll = cumulative[j+1]-cumulative[j]
        item = dict(chunk=j, count=scored, saturated=sum(r["clipped"] for r in rows),
                    stock_nll=nll, stock_ppl=math.exp(nll),
                    stock_clipped_nll=mean("stock_clipped_nll"))
        for label in raw:
            worst = max(rows, key=lambda x: abs(x[label+"_clipped_delta"]))
            loss = mean(label+"_nll")
            item[label] = dict(nll=loss, ppl=math.exp(loss), delta_nll=loss-nll,
                               top1=sum(x[label+"_top1"] for x in rows),
                               logp_rms=math.sqrt(mean_square(rows, label+"_rms")),
                               max_abs=max(x[label+"_max"] for x in rows),
                               worst_position=worst["position"],
                               worst_clipped_delta=worst[label+"_clipped_delta"])
        report.append(item)
    return report


def mean_square(rows, key):
    return math.fsum(r[key]**2 for r in rows)/len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("saved", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("ids", type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(compare(args.saved, args.log, args.ids, args.candidates, args.output),
                     indent=2, allow_nan=False))
