"""Validate and replay one raw Qwen4 GQA8 window using the paired L0 driver.

--window START:ROWS is zero based. --positions contains sparse rows only.
--query and --kv must either both be captured or both be omitted. With
--cpu-only no HIP module is loaded. The original files are mapped read-only.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

import gqa_bench as bench


class Capture(bench.Case):
    def __post_init__(self):
        bench.Case(self.start, self.rows)  # enforce prompt and context limits
        if self.policy != "captured":
            raise ValueError("expected captured positions")


def raw(path, shape, dtype):
    size = int(np.prod(shape))*np.dtype(dtype).itemsize
    if path.stat().st_size != size:
        raise ValueError(f"{path} has {path.stat().st_size} bytes, expected {size}")
    if not size:
        return np.empty(shape, dtype=dtype)
    return np.memmap(path, mode="r", dtype=dtype, shape=shape)


def page_stats(case, ids):
    """Match the even CTA alignment and full-prefix decision in gqax_pages."""
    if ids.shape != (case.rows-case.dense, 2052) or ids.dtype != np.dtype("<u4"):
        raise ValueError("wrong Qwen4 position layout")
    if np.any(ids[:, 2051]):
        raise ValueError("raw positions contain a nonzero selection error word")
    first = case.first+case.dense
    for begin in range(0, len(ids), 256):
        block = ids[begin:begin+256]
        n = first+begin+np.arange(len(block))
        end = (n//4)*4
        pages = block[:, :2048].reshape(-1, 512, 4)
        starts = pages[..., 0]
        if (np.any(starts % 4) or np.any(starts[:, 1:] <= starts[:, :-1])
                or np.any(starts[:, -1] >= end)
                or np.any(pages != starts[..., None]+np.arange(4, dtype=np.uint32))):
            raise ValueError(f"invalid complete pages near sparse row {begin}")
        # Ignored tail slots may be stale device workspace. Keep their bits.
        for j in range(3):
            take = n % 4 > j
            if np.any(block[take, 2048+j] != end[take]+j):
                raise ValueError(f"invalid causal suffix near sparse row {begin}")
    offset = case.dense % 2
    common = []
    runs = 0
    for i in range(0, len(ids), 256):
        chunks = ids[i:i+256, :2048:4]
        runs += int(len(chunks)+np.count_nonzero(np.diff(chunks, axis=1) != 4))
    for i in range(offset, len(ids)-1, 2):
        a, b = ids[i:i+2, :2048:4]
        common.append(np.intersect1d(a, b, assume_unique=True).size)
    # Both lists are valid and in increasing order. All 512 pages shared
    # implies equality of the active prefix, including the shorter causal tail.
    shared = common.count(512)
    return dict(start=case.start, first=case.first, rows=case.rows, dense=case.dense, sparse=len(ids),
                dense_pairs=case.dense//2, sparse_pairs=len(common), shared_pairs=shared,
                shared_pairs_pct=100*shared/len(common) if common else None,
                mean_pages_shared=sum(common)/len(common) if common else None,
                min_pages_shared=min(common, default=None), max_pages_shared=max(common, default=None),
                mean_page_runs=runs/len(ids) if len(ids) else None,
                rows_pairable=2*(case.dense//2+shared), rows_pairable_pct=200*(case.dense//2+shared)/case.rows)


def read_inputs(case, positions, query, kv):
    ids = raw(positions, (case.rows-case.dense, 2052), "<u4")
    info = page_stats(case, ids)
    info.update(positions=str(positions.resolve()), positions_sha256=hashlib.sha256(ids).hexdigest(),
                source="captured positions, synthetic Q and KV")
    if query is None and kv is None:
        return (None, None, ids), info
    if query is None or kv is None:
        raise ValueError("provide --query and --kv together")
    q = raw(query, (case.rows, 16, 512), "<f4")
    cache = raw(kv, (case.start+case.rows, 4, 8, 34), "u1")
    for i in range(0, len(q), 256):
        if not np.isfinite(q[i:i+256]).all():
            raise ValueError("invalid query or gate")
    scales = cache[..., :2].view("<f2")
    if not np.isfinite(scales).all() or np.any(scales < 0) or np.any(cache[..., 2:] == 128):
        raise ValueError("invalid Q8 scale or code")
    info.update(query=str(query.resolve()), q_sha256=hashlib.sha256(q).hexdigest(),
                kv=str(kv.resolve()), kv_sha256=hashlib.sha256(cache).hexdigest(),
                source="captured positions, Q and Q8 KV")
    return (q, cache, ids), info


def replay(case, inputs, argv):
    # The other process may be measuring with the original driver. Bind the
    # one capture only in this command, and retain all its synthetic probes.
    original_inputs, original_windows = bench.make_inputs, bench.windows

    def load(c, seed):
        if c is not case:
            return original_inputs(c, seed)
        if inputs[0] is None:
            q, cache, _ = original_inputs(bench.Case(c.start, c.rows), seed)
            return q, cache, inputs[2]
        return inputs

    try:
        bench.make_inputs = load
        bench.windows = lambda ts, windows: [case]
        bench.main(argv)
    finally:
        bench.make_inputs, bench.windows = original_inputs, original_windows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--window", required=True, help="zero-based START:ROWS")
    parser.add_argument("--positions", required=True, type=Path)
    parser.add_argument("--query", type=Path)
    parser.add_argument("--kv", type=Path)
    parser.add_argument("--layer", type=int, help="optional source layer identifier")
    parser.add_argument("--cpu-only", action="store_true", help="check files and pair statistics only")
    args, options = parser.parse_known_args(argv)
    if any(a.split("=")[0] in ("--t", "--window", "--out") for a in options):
        parser.error("a capture must specify exactly one window and output directory")
    if args.cpu_only and options:
        parser.error(f"unexpected CPU check options {options}")
    start, rows = map(int, args.window.split(":"))
    case = Capture(start, rows, "captured")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"choose a new or empty output folder {out}")
    info = dict(layer=args.layer, cpu_only=args.cpu_only, capture_driver_sha256=bench.sha(Path(__file__)),
                argv=sys.argv if argv is None else list(map(str, argv)), complete=False)
    try:
        inputs, stats = read_inputs(case, args.positions, args.query, args.kv)
        info.update(stats)
        print(case.name, "identical page sets", stats["shared_pairs"], "/", stats["sparse_pairs"],
              "mean common pages", stats["mean_pages_shared"], flush=True)
        if not args.cpu_only:
            replay(case, inputs, [str(args.root), "--out", str(out), *options])
        info["complete"] = True
    except BaseException as exc:
        info["error"] = str(exc)
        raise
    finally:
        bench.save(out/"capture.json", info)
        bench.write(out/"capture.csv", [{k: v for k, v in info.items() if k != "argv"}])
        if (out/"manifest.json").exists():
            manifest = bench.load(out/"manifest.json")
            manifest.update(capture=info, scope="GQA8 partials, "+info["source"]+", synthetic boundary probes")
            bench.save(out/"manifest.json", manifest)


if __name__ == "__main__":
    main()
