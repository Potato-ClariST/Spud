"""CPU-only paired route and activation drift from prefill capture sidecars."""
import os
import sys
sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "GOTO_NUM_THREADS"):
    os.environ[key] = "1"
if os.name == "nt":
    import ctypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x40):  # IDLE_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())
elif hasattr(os, "nice"):
    os.nice(19)

import argparse
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

NA = "N/A"
LAYER_COUNT = 40
WIDTH = 2048
TOP = 8
SLOTS = 256
BLOCK_BYTES = {"IQ3_XXS": 98, "IQ3_S": 110, "IQ4_XS": 136,
               "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf8"))


def sumfile(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def expected_identity(folder, model):
    # Exclude private strings from the report. Only hashes identify inputs.
    root = folder.parent
    show = load(root/"show.json")
    run = load(root/"run.json")
    inputs = load(root/"inputs.json")
    fmt = {"v35-iq3s": "UD-IQ3_S", "v35-q4": "UD-Q4_K_XL"}[model]
    require(fmt in run["model"], "wrong model/asset pairing")
    require(show["profile_status"] == "applied", "profile not applied")
    require(show["speculation"] == run["expected_mode"], "profile mode mismatch")
    rows = {}
    for task, info in inputs.items():
        ids = np.asarray(info["ids"], dtype="<u4")
        require(ids.ndim == 1 and 1 < len(ids) <= 262144, "token list")
        # The last input token is the first decode step in this path.
        t = len(ids)-1
        require(t not in rows, "ambiguous input length")
        rows[t] = (digest(ids), fingerprint(info["body"]))
    return dict(exe_sha256=run["exe_sha256"], model_path_sha256=fingerprint(run["model"]),
                cli_sha256=run["cli_sha256"],
                command_without_exe_sha256=fingerprint(run["cmd"][1:]),
                request_order_sha256=fingerprint(run["tasks"]),
                profile_sha256=fingerprint({k: show[k] for k in (
                    "profile_key", "settings", "effective_gpu_experts", "speculation", "ple_digest")}),
                effective=int(show["effective_gpu_experts"]), requests=rows), run["env"]


def coverage(folder):
    by_size = {}
    for b in folder.glob("prefill-*.bin"):
        m = re.fullmatch(r"prefill-(\d+)-(\d+)\.bin", b.name)
        require(m and b.with_suffix(".txt").is_file(), "missing capture metadata")
        t, layer = map(int, m.groups())
        by_size.setdefault(t, set()).add(layer)
    require(by_size and all(z == set(range(LAYER_COUNT)) for z in by_size.values()),
            "expected one complete 40-layer prefill per requested size")
    return sorted(by_size)


def layout(asset, layer):
    formats = []
    bytes_per_expert = 0
    for op in ("gate", "up", "down"):
        enc, shape, _ = asset["tensors"][f"blk.{layer}.ffn_{op}_exps.weight"]
        a, b = (2048, 512) if op != "down" else (512, 2048)
        require(enc in BLOCK_BYTES and shape == [a, b, SLOTS], "unknown expert layout")
        formats.append(enc)
        bytes_per_expert += (a*b//256)*BLOCK_BYTES[enc]
    return dict(gate_format=formats[0], up_format=formats[1], down_format=formats[2],
                triple_bytes=bytes_per_expert)


@dataclass
class Frame:
    x: np.ndarray
    logical: np.ndarray
    ranked: np.ndarray | None
    resident_count: int
    assignment: np.ndarray
    attempted: np.ndarray
    uploads: int
    active: np.ndarray
    host_pairs: np.ndarray
    tiles: int
    hashes: dict


def recover(ids, slots, first, rank_indices=None):
    """Recover logical IDs, verifying that rank indices still belong to their token."""
    require(len(ids) % TOP == 0 and len(ids) > 0, "invalid pair count")
    t = len(ids)//TOP
    require(slots.shape == (SLOTS,) and np.array_equal(np.sort(slots), np.arange(SLOTS)),
            "invalid logical-to-physical permutation")
    require(0 <= first <= SLOTS, "wrong resident boundary")
    token, physical = ids >> 8, ids & 255
    require(int(token.max()) < t and (np.bincount(token, minlength=t) == TOP).all(),
            "wrong routing fanout")
    require(len(np.unique(ids)) == len(ids), "repeated token/expert")
    inv = np.argsort(slots).astype("u1")
    stable = np.argsort(token, kind="stable").reshape(t, TOP)
    assigned = inv[physical]
    logical = np.sort(assigned[stable], axis=1)
    ranked = None
    if rank_indices is not None:
        require(rank_indices.shape == (t, TOP) and np.isfinite(rank_indices).all()
                and np.all((rank_indices >= 0) & (rank_indices < len(ids)))
                and np.array_equal(rank_indices, rank_indices.astype("<u4")), "bad rank index")
        pos = rank_indices.astype("<u4")
        require(len(np.unique(pos)) == len(ids) and np.all(token[pos] == np.arange(t)[:, None]),
                "missing, repeated or misplaced rank index")
        ranked = assigned[pos]
    host = (physical[stable] >= first).sum(axis=1)
    used = np.zeros(SLOTS, dtype=bool)
    used[assigned[physical >= first]] = True
    return logical, ranked, host, used, inv


def frame(base, t, layer):
    name = base/f"prefill-{t}-{layer}.bin"
    text = name.with_suffix(".txt")
    lines = text.read_text(encoding="utf-8-sig").splitlines()
    n, pos, first, resident, count = map(int, lines[0].split())
    require(n == t and pos == 0 and 0 <= first <= SLOTS, "capture header")
    data = np.memmap(name, mode="r", dtype="u1")
    off = 0

    def read(dtype, size):
        nonlocal off
        require(size >= 0, "negative span")
        values = np.frombuffer(data, dtype=dtype, count=size, offset=off)
        off += values.nbytes
        return values

    x = read("<f4", t*WIDTH).reshape(t, WIDTH)
    ids = read("<u4", t*TOP)
    total_tiles = 0

    def verify_tiles(blocks, rows, start, indices):
        nonlocal total_tiles
        d = read("<u4", blocks*3).reshape(blocks, 3)
        idx, row, length = d.T
        require(np.all(idx < len(indices)) and np.all((length > 0) & (length <= 64))
                and np.sum(length) == rows, "wrong tile geometry")
        # Split-tail kernels can schedule 16/32/64 descriptors out of row order.
        order = np.argsort(row)
        row, idx, length = row[order], idx[order], length[order]
        require(np.array_equal(row, np.cumsum(length)-length), "non-contiguous descriptor")
        require(np.array_equal(np.repeat(indices[idx], length.astype(int)),
                               ids[start:start+rows] & 255), "tile/expert mismatch")
        total_tiles += blocks

    verify_tiles(count, resident, 0, np.arange(first))
    if first > 0:
        read("u1", 256)  # fingerprints of the first gate and up matrix
    end = resident
    lists = []
    for line in lines[1:]:
        s, m, b, entries = line.split(" ", 3)
        start, size, blocks = int(s), int(m), int(b)
        order = np.asarray(json.loads(entries), dtype=int)+first
        require(start == end and end+size <= len(ids) and 1 <= len(order) <= 16
                and np.all((order >= first) & (order < SLOTS)), "bad staging list")
        verify_tiles(blocks, size, start, order)
        lists.extend(order)
        end += size
    require(end == len(ids) and len(lists) == len(set(lists)), "missing or duplicate slots")
    slots = read("u1", SLOTS)
    require(off == len(data), "unexpected capture bytes")
    hashes = dict(capture_sha256=digest(data), desc_sha256=sumfile(text), rank_source=NA,
                  rank_sha256=NA, permutation_sha256=digest(slots))
    rank = None
    for suffix in (".mix", ".ranks"):
        sidecar = name.with_suffix(suffix)
        if sidecar.exists():
            require(rank is None, "ambiguous rank sidecars")
            if suffix == ".mix":
                rank = np.fromfile(sidecar, "<f4").reshape(t, 16)[:, TOP:]
            else:
                rank = np.fromfile(sidecar, "<u4").reshape(t, TOP)
            hashes.update(rank_source=suffix[1:], rank_sha256=sumfile(sidecar))
    logical, ranked, host, used, inv = recover(ids, slots, first, rank)
    planned = np.zeros(SLOTS, dtype=bool)
    planned[inv[np.asarray(lists, dtype=int)]] = True
    require(np.all(planned[used]) and host.sum() == len(ids)-resident,
            "staged expert coverage")
    return Frame(x, logical, ranked, first, slots, planned, len(lines)-1, used, host, total_tiles, hashes)


def first_true(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else NA


def activation(a, b):
    """Use reference as denominator. Report non-finites explicitly, never mask them."""
    require(a.shape == b.shape and a.dtype == b.dtype == np.dtype("<f4"), "activation shape")
    nan_a = nan_b = inf_a = inf_b = 0
    xx = yy = xy = dd = maximum = 0.
    equal = []
    changed = 0
    for i in range(0, len(a), 128):
        x, y = a[i:i+128], b[i:i+128]
        changed_bits = x.view("<u4") != y.view("<u4")
        changed += int(changed_bits.sum())
        equal.append(~changed_bits.any(axis=1))
        nan_a += int(np.isnan(x).sum())
        nan_b += int(np.isnan(y).sum())
        inf_a += int(np.isinf(x).sum())
        inf_b += int(np.isinf(y).sum())
        if nan_a+nan_b+inf_a+inf_b:
            continue
        u = x.ravel().astype("f8")
        if not changed_bits.any():
            z = float(u@u)
            xx += z
            xy += z
            yy += z
            continue
        v = y.ravel().astype("f8")
        d = u-v
        xx += float(u@u)
        yy += float(v@v)
        xy += float(u@v)
        dd += float(d@d)
        maximum = max(maximum, float(abs(d).max()))
    same = np.concatenate(equal)
    finite = nan_a+nan_b+inf_a+inf_b == 0
    stats = dict(x_nan_a=nan_a, x_nan_b=nan_b, x_inf_a=inf_a, x_inf_b=inf_b,
                 x_changed_elements=changed, x_changed_tokens=len(a)-int(same.sum()),
                 x_first_token=first_true(~same),
                 x_rel_l2=(dd/xx)**.5 if finite and xx else NA,
                 x_cosine=max(-1., min(1., xy/(xx*yy)**.5)) if finite and xx and yy else NA,
                 x_maxabs=maximum if finite else NA)
    return stats, same


def compare(a, b, size):
    t = len(a.x)
    require(len(b.x) == t and len(a.logical) == len(b.logical) == t, "misaligned rows")
    x_metrics, same = activation(a.x, b.x)
    overlap = (a.logical[:, :, None] == b.logical[:, None, :]).sum(axis=(1, 2))
    exact = overlap == TOP
    ordered = top = None
    if a.ranked is not None and b.ranked is not None:
        ordered = np.all(a.ranked == b.ranked, axis=1)
        top = a.ranked[:, 0] == b.ranked[:, 0]
        require(np.all(exact[ordered]), "ordered mismatch")
    row = dict(x_metrics, overlap_hits=int(overlap.sum()), overlap=float(overlap.mean()/TOP),
               same_set=int(exact.sum()), set_exact=float(exact.mean()),
               ordered_exact=float(ordered.mean()) if ordered is not None else NA,
               same_ordered=int(ordered.sum()) if ordered is not None else NA,
               same_top1=int(top.sum()) if top is not None else NA,
               top1_exact=float(top.mean()) if top is not None else NA,
               first_set_token=first_true(~exact),
               first_ordered_token=first_true(~ordered) if ordered is not None else NA,
               first_top1_token=first_true(~top) if top is not None else NA,
               changed_slots=int((a.assignment != b.assignment).sum()),
               lost_resident=int(((a.assignment < a.resident_count) &
                                  (b.assignment >= b.resident_count)).sum()),
               gained_resident=int(((b.assignment < b.resident_count) &
                                    (a.assignment >= a.resident_count)).sum()),
               planned_removed=int((a.attempted & ~b.attempted).sum()),
               planned_added=int((b.attempted & ~a.attempted).sum()),
               active_host_removed=int((a.active & ~b.active).sum()),
               active_host_added=int((b.active & ~a.active).sum()),
               hardware_pcie_bytes=NA)
    for i, count in enumerate(np.bincount(overlap, minlength=9)):
        row[f"overlap_{i}"] = int(count)
    for suffix, src in (("_a", a), ("_b", b)):
        needed = int(src.active.sum())
        planned = int(src.attempted.sum())
        offload = int(src.host_pairs.sum())
        info = dict(resident_slots=src.resident_count, resident_pairs=t*TOP-offload,
                    host_pairs=offload, resident_hit=1-offload/(t*TOP), tiles=src.tiles,
                    upload_slabs=src.uploads, active_host_experts=needed, planned_experts=planned,
                    active_host_bytes=needed*size, plan_bytes=planned*size,
                    idle_plan_bytes=(planned-needed)*size, **src.hashes)
        row.update({k+suffix: v for k, v in info.items()})
    for name in ("host_pairs", "tiles", "active_host_bytes", "plan_bytes", "idle_plan_bytes"):
        row[name+"_delta"] = row[name+"_b"]-row[name+"_a"]
    # Hold placement A fixed while swapping routes first, then change placement.
    # These counterfactuals decompose counts; they do not estimate timings.
    fixed = a.assignment[b.logical] >= a.resident_count
    fixed_host = int(fixed.sum())
    fixed_bytes = len(np.unique(b.logical[fixed]))*size
    row.update(host_pairs_b_on_a=fixed_host,
               route_host_delta=fixed_host-row["host_pairs_a"],
               placement_host_delta=row["host_pairs_b"]-fixed_host,
               active_host_bytes_b_on_a=fixed_bytes,
               route_active_bytes_delta=fixed_bytes-row["active_host_bytes_a"],
               placement_active_bytes_delta=row["active_host_bytes_b"]-fixed_bytes)
    columns = [overlap, exact, ordered, top, same, a.host_pairs, b.host_pairs]
    return row, columns


def total(rows):
    timed = len(rows)
    t = rows[0]["prefill_rows"]
    n = t*timed
    ranked = sum(r["same_ordered"] != NA for r in rows)
    def agg(key):
        return sum(r[key] for r in rows)

    def initial(key):
        return next(((r["layer"], r[key]) for r in rows if r[key] != NA), (NA, NA))

    out = dict(input_tokens=t+1, prefill_rows=t, layers=timed, token_layers=n,
               rank_layers=ranked, overlap=agg("overlap_hits")/(n*TOP),
               set_exact=agg("same_set")/n, same_set=agg("same_set"),
               ordered_exact=agg("same_ordered")/n if ranked==timed else NA,
               top1_exact=agg("same_top1")/n if ranked==timed else NA,
               hardware_pcie_bytes=NA)
    for category, key in (("x", "x_first_token"), ("set", "first_set_token"),
                          ("ordered", "first_ordered_token"), ("top1", "first_top1_token")):
        layer, token = initial(key)
        out[f"first_{category}_layer"] = layer
        out[f"first_{category}_token"] = token
        out[f"earliest_{category}_token"] = min((r[key] for r in rows if r[key] != NA), default=NA)
    for k in ("x_nan_a","x_nan_b","x_inf_a","x_inf_b","x_changed_elements","x_changed_tokens",
              "resident_slots_a","resident_slots_b","changed_slots","lost_resident","gained_resident",
              "host_pairs_a","host_pairs_b","host_pairs_delta","tiles_a","tiles_b","tiles_delta",
              "active_host_bytes_a","active_host_bytes_b","active_host_bytes_delta",
              "plan_bytes_a","plan_bytes_b","plan_bytes_delta","idle_plan_bytes_a",
              "idle_plan_bytes_b","idle_plan_bytes_delta","active_host_removed","active_host_added",
              "planned_added","planned_removed","resident_pairs_a","resident_pairs_b",
              "upload_slabs_a","upload_slabs_b","planned_experts_a","planned_experts_b",
              "active_host_experts_a","active_host_experts_b","host_pairs_b_on_a",
              "route_host_delta","placement_host_delta","active_host_bytes_b_on_a",
              "route_active_bytes_delta","placement_active_bytes_delta"):
        out[k] = agg(k)
    for k in ("x_rel_l2", "x_maxabs", "x_cosine"):
        vals = [r[k] for r in rows]
        out[k+"_last"] = vals[-1]
        out[k+"_worst"] = (min if k=="x_cosine" else max)(vals) if NA not in vals else NA
    for side in ("a", "b"):
        out[f"resident_hit_{side}"] = 1-out[f"host_pairs_{side}"]/(n*TOP)
    out["resident_hit_b_on_a"] = 1-out["host_pairs_b_on_a"]/(n*TOP)
    return out


def write_csv(path, values):
    with path.open("x", encoding="utf8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def check_identity(ref, test, cross):
    different = [k for k in ref if ref[k] != test[k] and not (cross and k == "exe_sha256")]
    require(not different, f"unmatched identity fields {different}")


def check_stream(folder, summary, side):
    """Extract only flat numeric stream counters from development probe files."""
    t = summary["prefill_rows"]
    tasks = load(folder.parent/"inputs.json")
    task = next(name for name, case in tasks.items() if len(case["ids"]) == t+1)
    keys = ("pairs", "triples", "weight_bytes", "replica_bytes", "transfers", "copies")
    row = dict.fromkeys(keys, NA)
    path = folder.parent/(task+".json")
    if task in ("2k", "8k") and path.is_file():
        pattern = rb'"prefill_stream"\s*:\s*(\{[^{}]{0,512}\})'
        values = re.findall(pattern, path.read_bytes())
        require(len(values) <= 1, "ambiguous stream counters")
        if values:
            stats = json.loads(values[0])
            require(all(type(stats.get(k)) is int and stats[k] >= 0 for k in keys), "bad stream counters")
            row = {k: stats[k] for k in keys}
            require(row["pairs"] == summary["host_pairs_"+side] and
                    row["transfers"] == summary["upload_slabs_"+side] and
                    row["triples"] == summary["planned_experts_"+side] and
                    row["weight_bytes"] + row["replica_bytes"] == summary["plan_bytes_"+side],
                    "stream counters disagree with capture")
    summary.update({"stream_"+k+"_"+side: v for k, v in row.items()})


def run(args):
    a, b = args.base.resolve(), args.trial.resolve()
    out = args.out.resolve()
    sizes = coverage(a)
    require(sizes == coverage(b), "different prefill sizes")
    ref, env_a = expected_identity(a, args.model)
    test, env_b = expected_identity(b, args.model)
    check_identity(ref, test, args.cross_binary_fp16)
    require(set(sizes) == set(ref["requests"]), "expected one complete capture for every input")
    require(a != b or args.self_test, "require --self-test to compare a capture with itself")
    require(a == b or not args.self_test, "self-test requires one source")
    settings = [k for k in (
        "SPUD_I8_PREFILL", "SPUD_I8_REUSE", "SPUD_I8_MIN_PAIRS", "SPUD_I8_MIN_TOKENS",
        "SPUD_I8_MAX_TOKENS", "SPUD_I8_MAX_ROWS", "SPUD_I8_HEADER","SPUD_I8_EARLY",
        "SPUD_I8_SCHEDULE","SPUD_I8_FROM_LAYER","SPUD_I8_DEFER")]
    if a != b:
        fp16_control = args.cross_binary_fp16 or args.fp16_control
        for folder, env, active in ((a, env_a, args.int8_control), (b, env_b, not fp16_control)):
            require("SPUD_I8_PREFILL" in env and (env["SPUD_I8_PREFILL"] != "off") == active,
                    "mismatched INT8 mode")
            log = (folder.parent/"live"/"worker.log").read_text(encoding="utf8", errors="replace")
            require(("i8-prefill hit" in log) == active, "unconfirmed INT8 dispatcher")
    asset = load(args.assets)[args.model]
    out.mkdir(parents=True, exist_ok=False)
    status = dict(self_test=args.self_test, model=args.model, assets_sha256=sumfile(args.assets),
                  recorded_gguf_sha256=asset["sha256"], recorded_tokenizer_sha256=asset["tok_sha"],
                  int8_control=args.int8_control,fp16_control=args.cross_binary_fp16 or args.fp16_control,
                  cross_binary_fp16=args.cross_binary_fp16, trial_exe_sha256=test["exe_sha256"],
                  script_sha256=sumfile(Path(__file__)), ref={k: env_a.get(k, NA) for k in settings},
                  trial={k: env_b.get(k, NA) for k in settings}, **ref)
    (out/"identity.json").write_text(json.dumps(status, indent=2), encoding="utf8")
    rows, summaries = [], []
    with gzip.open(out/"tokens.csv.gz", "xt", encoding="utf8", newline="", compresslevel=2) as dst:
        w = csv.writer(dst, lineterminator="\n")
        w.writerow(["prefill_rows", "layer", "token", "intersection", "set_exact", "ordered_exact",
                    "top1_exact", "x_bitwise_exact", "host_pairs_a", "host_pairs_b"])
        for t in sizes:
            layers = []
            where = {"set": np.full(t, -1, dtype=int), "x": np.full(t, -1, dtype=int),
                     "ordered": np.full(t, -1, dtype=int), "top1": np.full(t, -1, dtype=int)}
            for layer in range(LAYER_COUNT):
                r = dict(input_tokens=t+1, prefill_rows=t, layer=layer, ids_sha256=ref["requests"][t][0],
                         **layout(asset, layer))
                left = frame(a, t, layer)
                right = frame(b, t, layer) if a != b else left
                stats, columns = compare(left, right, r["triple_bytes"])
                r.update(stats)
                layers.append(r)
                for field, values in zip(("set", "ordered", "top1", "x"), columns[1:5]):
                    if values is not None:
                        where[field][(~values) & (where[field] < 0)] = layer
                data = [([NA]*t if v is None else v.astype(int).tolist()) for v in columns]
                w.writerows(zip([t]*t, [layer]*t, range(t), *data))
                del left, right
            summary = total(layers)
            for folder, side in ((a, "a"), (b, "b")):
                check_stream(folder, summary, side)
            require(summary["resident_slots_a"] == summary["resident_slots_b"] == ref["effective"],
                    "unexpected live resident count")
            rows.extend(layers)
            summaries.append(summary)
            first = []
            for i in range(t):
                values = {k+"_layer": int(v[i]) if v[i] >= 0 else NA for k, v in where.items()}
                first.append(dict(token=i, **values))
            write_csv(out/f"first-{t}.csv", first)
            print(t, "set exact", summary["set_exact"], "overlap", summary["overlap"],
                  "ordered", summary["ordered_exact"], "max L2", summary["x_rel_l2_worst"],
                  "plan delta", summary["plan_bytes_delta"], flush=True)
    write_csv(out/"layers.csv", rows)
    write_csv(out/"milestones.csv", [{k: r[k] for k in (
        "prefill_rows", "layer", "gate_format", "up_format", "down_format", "x_rel_l2", "x_cosine",
        "x_maxabs", "overlap", "set_exact", "ordered_exact", "top1_exact", "resident_hit_a",
        "resident_hit_b", "changed_slots", "route_host_delta", "placement_host_delta")}
        for r in rows if r["layer"] in (0, 1, 2, 8, 15, 24, 31, 39)])
    write_csv(out/"summary.csv", summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--assets", type=Path,
                   default=Path("benchmark-results/wmma-gfx1201-da5b3d9/unsloth/assets.json"))
    p.add_argument("--model", choices=("v35-iq3s","v35-q4"), default="v35-iq3s")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--fp16-control", action="store_true", help="two off runs with the same binary")
    g.add_argument("--int8-control", action="store_true", help="two active runs with the same binary")
    g.add_argument("--cross-binary-fp16", action="store_true", help="allow two binaries for off/off only")
    run(p.parse_args())
