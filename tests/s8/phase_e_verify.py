"""Require a matched 128K answer and no pooled Rust loss regression."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

import phase_e
import kv_rust
import rust_controls
from quality import decoder
from retrieval_controls import answer


def components(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    pairs = [(name, flag) for name in rust_controls.NAMES for flag in (False, True)]
    for r, (name, flag) in zip(rows, pairs, strict=True):
        if (r["case"] != name or r["stock_input"] is not flag
                or not 0 <= r["changed_sets"] <= 256
                or not 0 <= r["residual"] < math.inf
                or any(not 0 <= v < math.inf for v in r["delta"].values())):
            raise ValueError("invalid feed-forward control")
    results = {}
    for label, group in (("spud", rows[::2]), ("stock_mixed_input", rows[1::2])):
        results[label] = {
            "changed_expert_sets": sum(r["changed_sets"] for r in group),
            "mean_relative_l2": {key: mean(r["delta"][key] for r in group)
                                 for key in group[0]["delta"]},
            "residual_mean": mean(r["residual"] for r in group),
            "residual_max": max(r["residual"] for r in group),
        }
    return results


def prompt_ids(folder):
    phase_e.checked(folder / "long.txt", phase_e.LONG)
    first = (folder / "long.txt").read_bytes().splitlines()[:1]
    if first != (folder / "stock-128.txt").read_bytes().splitlines():
        raise ValueError("changed stock input")
    return list(map(int, first[0].split()[3:]))


def extra_inputs(folder):
    phase_e.checked(folder / "mid.txt")
    phase_e.checked(folder / "moves.txt", phase_e.MOVES)
    phase_e.checked(folder / "long.txt", phase_e.LONG)
    lines = []
    for path in ("mid.txt", "moves.txt", "long.txt"):
        lines.extend((folder / path).read_bytes().splitlines()[int(path == "long.txt"):])
    return b"\n".join(lines) + b"\n"


def extra_checks(folder, decode, rust):
    cases = folder / "extra" / "cases.txt"
    if cases.read_bytes().splitlines() != extra_inputs(folder).splitlines():
        raise ValueError("wrong regression inputs")
    stock = [json.loads(s) for s in (folder / "stock.jsonl").read_text().splitlines()]
    rows = [json.loads(s) for s in (cases.parent / "q8-k.jsonl").read_text().splitlines()]
    if (len(rows) != 8 or len(stock) != 5
            or any(r["ctx"] != 262144 or r["kv_k"] != "q8" or r["kv_v"] != "q8" for r in stock)):
        raise ValueError("invalid controls")
    phase_e.check_generation(stock[0], "middle", 32768)
    scores = {"stock": kv_rust.score("stock", stock[1:]),
              "spud": kv_rust.score("q8-groups", rows[1:5])}
    for engine, key in (("stock", "stock"), ("spud", "wmma")):
        for name in kv_rust.NAMES:
            if not math.isclose(scores[engine]["prefill_nll"][name], rust["windows"][name][key],
                                rel_tol=1e-10):
                raise ValueError(f"repeated prefill changed for {name}")
    answers = {}
    for row, name in zip([rows[0], *rows[5:]], ["middle", "early", "late", "mid256"], strict=True):
        phase_e.check_generation(row, name, 262112 if name == "mid256" else 32768)
        if any(row[k] != rows[1][k] for k in ("ctx", "kernels", "prefill_tile", "gpu_experts")):
            raise ValueError("regression settings changed")
        answers[name] = answer(decode, row["generated"])
    return dict(expressions=answers, stock_32k_ids_equal=stock[0]["generated"] == rows[0]["generated"],
                single_token={key: value["nll"] for key, value in scores.items()})


def retrieval(folder, run, decode):
    prompt = prompt_ids(folder)
    if (run / "cases.txt").read_bytes().splitlines() != (folder / "stock-128.txt").read_bytes().splitlines():
        raise ValueError("changed 128K input")
    stock = json.loads((folder / "stock-128.jsonl").read_text())
    hip = json.loads((run / "q8-k.jsonl").read_text())
    cli = json.loads((folder / "cli-128.json").read_text())
    if (json.loads((folder / "cli-tokens.json").read_text())["tokens"] != prompt
            or cli["prompt_tokens"] != len(prompt) or cli["ctx"] != 262144
            or cli["kv_k"] != "q8" or cli["kv_v"] != "q8"
            or cli["prefill_tiles"] != 32 or cli["threads"] != 8 or cli["speculation"] != "off"
            or cli["placement"]["kernels"] != hip["kernels"]
            or cli["placement"]["gpu_experts"] != hip["gpu_experts"]
            or cli["placement"]["cpu_activations"] != hip["cpu_activations"]
            or cli["generated"] != hip["generated"]):
        raise ValueError("release executable disagrees with the test runner")
    for r in (stock, hip):
        phase_e.check_generation(r, "mid128", 131072)
        if r["ctx"] != 262144:
            raise ValueError("wrong context")
    k = hip["kernels"]
    if (stock["kv_k"] != "q8" or stock["kv_v"] != "q8" or k["kv_v"] != "q8"
            or hip["cpu_activations"] != "q8-k" or hip["gpu_experts"] != 3270
            or hip["prefill_tile"] != 4096 or not hip["promoted"] or k["fp32_scan"]
            or not all(k[f] for f in ("stream_experts", "rdna4", "gpu_prompt_groups", "packed_kv"))):
        raise ValueError("wrong runtime settings")
    return dict(tokens=131072, ctx=262144, kv=["q8", "q8"], long_sha256=phase_e.LONG,
                release_matched=True,
                stock=answer(decode, stock["generated"]), spud=answer(decode, hip["generated"]),
                generated=hip["generated"], identical_ids=hip["generated"] == stock["generated"],
                mode="wmma")


def require_passed(result):
    r = result["retrieval"]
    if not (r["stock"]["correct"] and r["spud"]["correct"] and r["identical_ids"]
            and len(r["generated"]) == 32):
        raise ValueError("retrieval mismatch")
    if "extra" in result:
        extra = result["extra"]
        scores = extra["single_token"]
        if scores["spud"]["aggregate"] > scores["stock"]["aggregate"]:
            raise ValueError("single-token Rust perplexity regression")
        for name in ("early", "late", "mid256"):
            if not extra["expressions"][name]["correct"]:
                raise ValueError(f"retrieval regression on {name}")
    for group in result["layer_23"].values():
        if group["changed_expert_sets"] or group["residual_max"] > 1e-3:
            raise ValueError("layer 23 regression")
    for label in ("original", "combined"):
        group = result["rust"]["groups"][label]
        if group[r["mode"]]["ppl"] > group["stock"]["ppl"]:
            raise ValueError(f"Rust perplexity regression on {label}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--run", type=Path, help="s8_quality directory")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--extended", action="store_true", help="Include 32K, single steps and near-capacity")
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    if args.prepare:
        text = decoder(args.model)(prompt_ids(args.folder))
        (args.folder / "mid128.py.txt").write_bytes(text.encode("utf8"))
        if args.extended:
            (args.folder / "extra").mkdir(exist_ok=True)
            (args.folder / "extra/cases.txt").write_bytes(extra_inputs(args.folder))
        raise SystemExit(0)
    if not args.run:
        parser.error("report needs --run")
    decode = decoder(args.model)
    result = dict(layer_23=components(args.folder / "ffn.jsonl"),
                  retrieval=retrieval(args.folder, args.run, decode),
                  rust=rust_controls.report(args.folder, layers=True))
    if args.extended:
        result["extra"] = extra_checks(args.folder, decode, result["rust"])
    require_passed(result)
    print(json.dumps(result, indent=2, allow_nan=False))
