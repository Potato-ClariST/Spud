"""Verify and summarize the matched midpoint traces and CPU control."""
import argparse
import json
import math
from pathlib import Path

from heldout import correct
from phase_e import checked, check_generation, DIGEST, LONG
from quality import decoder


CASES = {"mid128": 131072, "middle": 32768}
MODES = ("baseline", "include", "exclude", "scalar_attention", "serial_scan",
         "rotate_32", "rotate_64", "rotate_96", "repeat")


def answer(decode, ids):
    text = decode(ids)
    return {"answer": text.partition("\n")[0].strip(), "correct": correct(text, 23, 19)}


def summary(row, name, mode, decode):
    n = CASES[name]
    ids = row["generated"]
    if (row["case"] != name or row["mode"] != mode or row["tokens"] != n
            or row["rule"] != n // 2 or row["blocks"] != 5 or not 1 <= len(ids) <= 32
            or any(type(i) is not int or not 0 <= i < 248320 for i in ids)
            or row["top"] != ids[0] or not math.isfinite(row["units_minus_rate"])
            or not 0 <= row["delta_logits"] < math.inf):
        raise ValueError(f"invalid {name} {mode} row")
    drift = row["last_row_layer_drift"]
    if len(drift) != 40 or any(not 0 <= v < math.inf for v in drift):
        raise ValueError("incomplete residual trace")
    if mode in ("baseline", "repeat") and (any(drift) or row["delta_logits"]):
        raise ValueError("checkpoint replay diverged")
    queries = row["queries"]
    expected = [(l, p) for l in range(3, 40, 4) for p in range(n-23, n)]
    for q, (layer, pos) in zip(queries, expected, strict=True):
        ranks = q["ranks"]
        if (q["layer"] != layer or q["pos"] != pos or len(ranks) != 5 or len(set(ranks)) != 5
                or any(type(r) is not int or not 1 <= r <= (pos + 1) // 4 for r in ranks)):
            raise ValueError("invalid rule ranks")
    last = [q for q in queries if q["pos"] == n-1]
    if any(not 0 <= q["score_rel_l2"] <= 1e-5 or type(q["fp64_same_pools"]) is not bool
           for q in last):
        raise ValueError("invalid score check")
    return {
        **answer(decode, ids),
        "units_minus_rate": row["units_minus_rate"],
        "first_changed_layer": next((i for i, v in enumerate(drift) if v), None),
        "relative_logit_change": row["delta_logits"],
        "pre_edit_rows_with_all_blocks": sum(max(q["ranks"]) <= 512 for q in queries),
        "worst_final_rank": max(max(q["ranks"]) for q in last),
        "max_final_score_rel_l2": max(q["score_rel_l2"] for q in last),
        "final_fp64_selections_equal": sum(q["fp64_same_pools"] for q in last),
    }


def prepare(folder):
    checked(folder / "long.txt", LONG)
    case = (folder / "long.txt").read_bytes().splitlines()[0]
    (folder / "stock-128.txt").write_bytes(case + b"\n")


def report(folder, model):
    checked(folder / "long.txt", LONG)
    checked(folder / "mid.txt", DIGEST)
    stock_input = (folder / "stock-128.txt").read_bytes().splitlines()
    if stock_input != (folder / "long.txt").read_bytes().splitlines()[:1]:
        raise ValueError("wrong stock IDs")
    decode = decoder(model)
    results = {name: {} for name in CASES}
    for path, batch in [("retrieval.jsonl", 4096), ("matched.jsonl", 256)]:
        lines = (folder / path).read_text().splitlines()
        order = [(name, mode) for name in CASES for mode in MODES
                 if batch == 4096 or not mode.startswith("rotate_")]
        for (name, mode), line in zip(order, lines, strict=True):
            row = json.loads(line)
            if row["batch"] != batch:
                raise ValueError("incorrect batch size")
            result = summary(row, name, mode, decode)
            if mode == "baseline":
                original = row
            if mode == "repeat" and dict(row, mode="baseline") != original:
                raise ValueError("repeated trace changed")
            results[name].setdefault(f"batch_{batch}", {})[mode] = result
    stock = json.loads((folder / "stock-128.jsonl").read_text())
    check_generation(stock, "mid128", CASES["mid128"])
    if stock["ctx"] != 262144 or stock["kv_k"] != "q8" or stock["kv_v"] != "q8":
        raise ValueError("incorrect stock KV")
    results["mid128"]["stock"] = answer(decode, stock["generated"])
    return {"mid_sha256": DIGEST, "long_sha256": LONG, "cases": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.folder)
    else:
        if not args.model:
            parser.error("report needs --model")
        print(json.dumps(report(args.folder, args.model), indent=2, allow_nan=False))
