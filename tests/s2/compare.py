"""Compare local S2 captures. Never emit activations, paths or weights."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

# SHA-256 of LF-separated "input_id capture_flag" records.
RECIPES = {
    "short": "f16550a348d3785b5fafbca33ff5953f953250b2a8ff82b3e528e3837e544d79",
    "code": "03f0baf3dcc75704e47e1232b3996c8a3c130d47860dac356fdcd7ba2f458581",
    "long": "55e8e820fa13ecefedc41c78c134d3ca038053c3825a44c54c678f476ddfb38f",
}
COMMON = {"l_last": 8192, "logits": 248320}
HC = {"hc_gate": 8192, "hc_inject": 4, "hc_mixed": 2048}
DELTA = {"q_conv_predelta": 2048, "k_conv_predelta": 2048, "beta_alpha": 64, "final_output": 4096}
SPARSE = {"Qcur_reshaped": 4096, "gate_reshaped": 4096, "indexer_k_raw": 128, "attn_gated": 4096}
MOE = {"ffn_moe_logits": 256, "ffn_moe_topk": 8, "ffn_moe_weights_norm": 8,
       "shared_expert_gate_sigmoid": 1, "ffn_out": 2048}
PLE = {"ple_rows": 16, "ple_embd": 2048, "ple_gate": 4, "ple_conv_out": 8192}
KV = {"key_input": 512, "value_input": 512, "key_q8": 512, "value_q8": 512}
WIDTH = COMMON | HC | DELTA | SPARSE | MOE | PLE | KV | {"hc_combine": 8192, "indexer_pool_k_new": 128}
INTS = {"ple_rows", "ffn_moe_topk", "selected"}
INDEX = {"indexer_q", "indexer_k", "indexer_score"}
LIMIT = 1e-3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_selection(ids, n):
    blocks, tail = divmod(n, 4)
    end = 4 * min(blocks, 512)
    require(len(ids) == end + tail and (np.diff(ids) > 0).all(), "selection count or order")
    complete = ids[:end].reshape(-1, 4)
    require((complete >= 0).all() and (complete < 4 * blocks).all() and
            (complete[:, 0] % 4 == 0).all() and
            np.array_equal(complete, complete[:, :1] + np.arange(4)),
            "partial or out-of-range block")
    require(np.array_equal(ids[end:], np.arange(4 * blocks, n)), "wrong causal tail")


def expected(pos, hip, extra):
    yield "logits", -1, 0
    for layer in range(40):
        yield "l_last", layer, 0
        if layer % 4 == 3:
            yield "selected", layer, 0
            if not hip and pos >= 2050:
                for op in INDEX:
                    yield op, layer, 0
            if extra:
                for op in KV:
                    yield op, layer, 0
        if hip:
            if extra:
                yield "ffn_moe_logits", layer, 0
            continue
        if layer == 1:
            for op in PLE:
                yield op, -1 if op in ("ple_rows", "ple_embd") else layer, 0
        for op in HC:
            for sub in (0, 1):
                yield op, layer, sub
        yield "hc_combine", layer, 0
        for op in (SPARSE if layer % 4 == 3 else DELTA):
            yield op, layer, 0
        if layer % 4 == 3 and pos % 4 == 3:
            yield "indexer_pool_k_new", layer, 0
        for op in MOE:
            yield op, layer, 0


def read(path, positions, hip, extra, logits_only=False):
    tensors = {}
    with path.open("rb") as f:
        while header := f.readline(128):
            p, *names, kind, width = header.decode("ascii").split()
            p, width = int(p), int(width)
            require(header.endswith(b"\n") and p in positions and 0 < width <= 248320 and
                    names and kind in ("i", "f"), "invalid record")
            buf = f.read(4 * width)
            require(len(buf) == 4 * width, "truncated tensor")
            # ggml also names derived views, e.g. "hc_gate-0 (reshaped)".
            if len(names) > 1 or names[0] == "hc_gate":
                continue
            op, _, layer = names[0].partition("-")
            layer = int(layer) if layer else -1
            x = np.frombuffer(buf, "<" + kind + "4")
            if op == "kq_mask_qsa":
                require(kind == "f" and width >= p + 1 and ((x == 0) | np.isneginf(x)).all(),
                        "bad QSA mask")
                x = np.flatnonzero(x == 0).astype("<i4")
                op, kind = "selected", "i"
            if op == "selected":
                validate_selection(x, p + 1)
            elif op in INDEX:
                # The CPU graph pads to a multiple of its cache alignment.
                count = (p + 1) // 4
                used = {"indexer_q": 512, "indexer_k": 128 * count, "indexer_score": count}[op]
                require(width >= used and np.isfinite(x[:used]).all(), f"invalid {op}")
                if op == "indexer_score":
                    require(np.isneginf(x[used:]).all(), "visible padded score")
                x = x[:used]
            else:
                require(width == WIDTH[op] and np.isfinite(x).all(), f"invalid {op} {p} {layer}")
            require((kind == "i") == (op in INTS), "wrong dtype")
            if op == "ffn_moe_topk":
                require(len(np.unique(x)) == 8 and ((0 <= x) & (x < 256)).all(), "invalid experts")
            if op == "ple_rows":
                require(((0 <= x) & (x < 160003584)).all(), "invalid PLE address")
            if op == "indexer_pool_k_new" and p % 4 != 3:
                continue  # upstream scratch for incomplete pools
            key = (p, op, layer, 0)
            if op in HC and key in tensors:
                key = (p, op, layer, 1)
            require(key not in tensors, f"duplicate {key}")
            tensors[key] = x
    keys = ({(p, "logits", -1, 0) for p in positions} if logits_only else
            {(p, *key) for p in positions for key in expected(p, hip, extra)})
    require(tensors.keys() == keys, f"capture coverage differs {list(keys ^ tensors.keys())[:4]}")
    return tensors


def index_fixture(trace, positions, path):
    """Independent FP64 score check and common-input fixture for the HIP selector."""
    worst = 0.
    with path.open("wb") as output:
        for p in positions:
            for layer in range(3, 40, 4):
                q, keys, scores, ids = (trace[p, op, layer, 0] for op in
                                        ("indexer_q", "indexer_k", "indexer_score", "selected"))
                dots = keys.reshape(-1, 128).astype(np.float64) @ q.reshape(4, 128).astype(np.float64).T
                expected_scores = np.maximum(dots, 0).sum(axis=1) / math.sqrt(128)
                error = np.linalg.norm(scores - expected_scores) / max(np.linalg.norm(scores), 1e-15)
                require(error <= 1e-5, f"index scores at {p} layer {layer}")
                worst = max(worst, float(error))
                for values in (q, keys, scores, ids):
                    output.write(values.tobytes())
    return worst


def score(logits, target):
    z = logits.astype(np.float64)
    z -= z.max()
    return math.log(np.exp(z).sum()) - float(z[target])


def predictions(trace, ids, positions, score_all):
    logits = [trace[p, "logits", -1, 0] for p in positions]
    result = {"greedy": [int(v.argmax()) for v in logits]}
    if score_all:
        nll = math.fsum(score(v, target) for v, target in zip(logits[:-1], ids[1:], strict=True))
        n = len(ids) - 1
        result.update(count=n, sum_nll=nll, perplexity=math.exp(nll / n))
    else:
        result["retrieval"] = result["greedy"][-3:] == [2783, 339, 787]
    return result


def compare(reference, candidate):
    stats = {}
    selections = {}
    first_layer = None
    first_route = None
    first_cache = None
    for key, a in reference.items():
        if key not in candidate:
            continue
        p, op, layer, sub = key
        b = candidate[key]
        require(a.shape == b.shape and a.dtype == b.dtype, "incompatible taps")
        label = op + (("_ffn" if sub else "_attn") if op in HC else "")
        item = stats.setdefault(label, {"count": 0, "different": 0})
        item["count"] += 1
        same = np.array_equal(a, b)
        if not same:
            item["different"] += 1
            if op in ("key_q8", "value_q8") and first_cache is None:
                i = int(np.flatnonzero(a != b)[0])
                first_cache = [p, layer, op, i]
        if op == "selected":
            per_pos = selections.setdefault(p, {"matches": 0, "different_blocks": {}})
            per_pos["matches"] += int(same)
            if not same:
                per_pos["different_blocks"][layer] = int(np.setdiff1d(a, b).size // 4)
        if op == "ffn_moe_logits":
            ranks = [np.argsort(-v, kind="stable")[:8] for v in (a, b)]
            if set(ranks[0]) != set(ranks[1]) and first_route is None:
                first_route = [p, layer, *(r.tolist() for r in ranks)]
        if op in INTS:
            continue
        a64 = a.astype(np.float64)
        diff = b.astype(np.float64) - a64
        relative = math.sqrt(float(diff @ diff) / max(float(a64 @ a64), 1e-30))
        item["max_abs"] = max(item.get("max_abs", 0), float(np.abs(diff).max()))
        if relative > item.get("max_l2", -1):
            item.update(max_l2=relative, worst=[p, layer])
        if relative > LIMIT:
            item["over_1e-3"] = item.get("over_1e-3", 0) + 1
            if op == "l_last" and first_layer is None:
                first_layer = [p, layer, relative]
    return dict(metrics=stats, selection=selections, first_layer_over_1e_3=first_layer,
                first_route_change=first_route, first_cache_change=first_cache)


def analyze(root, case):
    raw = (root / f"{case}.txt").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RECIPES[case], "recipe hash mismatch")
    rows = [tuple(map(int, line.split())) for line in raw.splitlines()]
    ids = [token for token, _ in rows]
    positions = [p for p, (_, take) in enumerate(rows) if take]
    short = case == "short"
    modes = ["stock", "hip", "hip8"]
    pairs = [("hip", "hip8"), ("stock", "hip"), ("stock", "hip8")]
    if short:
        modes += ["aligned", "float", "scalar", "scalar8"]
        pairs += [(m, "scalar") for m in ("stock", "aligned", "float")]
        pairs += [("scalar", "scalar8"), ("scalar", "hip"), ("scalar8", "hip8")]
    traces = {m: read(root / f"{case}-{m}.bin", positions, m.startswith("hip"),
                      short and m in ("hip8", "scalar8"), logits_only=case == "code") for m in modes}
    scores = {m: predictions(t, ids, positions, case != "long") for m, t in traces.items()}
    diffs = {f"{a}/{b}": compare(traces[a], traces[b]) for a, b in pairs}
    for a, b in pairs:
        diffs[f"{a}/{b}"]["greedy_changes"] = [
            [p, x, y] for p, x, y in zip(positions, scores[a]["greedy"], scores[b]["greedy"], strict=True)
            if x != y]
    result = dict(recipe=RECIPES[case], positions=positions, scores=scores, comparisons=diffs)
    if case == "long":
        result["index_fp64_max_l2"] = index_fixture(traces["stock"], positions, root / "index.bin")
    return result


def check(report):
    small = report["short"]
    for pair in ["float/scalar", "scalar/hip", "scalar8/hip8"]:
        a, b = pair.split("/")
        stats = small["comparisons"][pair]["metrics"]
        for op in COMMON:
            require(stats[op]["max_l2"] <= LIMIT, f"{pair} {op} exceeded {LIMIT}")
        require(small["scores"][a]["greedy"] == small["scores"][b]["greedy"], pair)
    # PLE addresses and source row bytes are independent of activation precision.
    for pair in ["stock/scalar", "float/scalar"]:
        stats = small["comparisons"][pair]["metrics"]
        for op in ["ple_rows", "ple_embd"]:
            require(stats[op]["different"] == 0, f"{pair} {op}")
    for op, stats in small["comparisons"]["float/scalar"]["metrics"].items():
        if op in INTS:
            require(stats["different"] == 0, op)
        else:
            require(stats["max_l2"] <= 1e-5, op)
    require(all(x["retrieval"] for x in report["long"]["scores"].values()), "retrieval")


if __name__ == "__main__":
    base = Path(sys.argv[1])
    result = {case: analyze(base, case) for case in RECIPES}
    (base / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False),
                                          encoding="ascii")
    for case, outcome in result.items():
        for mode, scores in outcome["scores"].items():
            print(case, mode, {k: v for k, v in scores.items() if k != "greedy"})
        for pair, metrics in outcome["comparisons"].items():
            print(pair, metrics["first_layer_over_1e_3"], metrics["metrics"]["logits"])
    check(result)
