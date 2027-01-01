"""Fail a paired Gate 3 or Gate 4 run on token drift, even inside thinking."""

import argparse
import json
from pathlib import Path


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def compare(plain, companion):
    for r in [plain, companion]:
        require(r["startup"]["audit"], "bad startup audit")
        require(r["metrics"], "missing metrics")
    quality = "quality_passed" in plain["results"]
    if quality:
        for r in [plain, companion]:
            results = r["results"]
            require(results["quality_passed"] == results["quality_total"] == 8, "quality")
            require(results["items"][-1]["ok"], "rollback")
        require(plain["results"]["items"] == companion["results"]["items"], "answer drift")
    else:
        require(plain["results"]["message_sha256"] == companion["results"]["message_sha256"],
                "message drift")
    pairs = []
    for i, r in enumerate([plain, companion]):
        metrics = r["metrics"]
        # A cancelled stream can emit its own short metrics record.
        if quality:
            require(len(metrics) in (10, 11), "expected eight tasks and a cold/retry pair")
            metrics = metrics[:9] + metrics[-1:]
            require(metrics[-2]["prompt"] > 2048, "short rollback prompt")
        else:
            require(len(metrics) == 2 and r["results"]["match"], "cold/retry")
        for m in metrics:
            require(bool(m["mtp_depth"]) == bool(i), "wrong speculation mode")
            require(len(m["tokens_sha256"]) == 64 and m["generated"] > 0, "missing output")
        require(metrics[-1]["cached"] == metrics[-1]["prompt"] - 1, "cache miss")
        trace = [(m["prompt"], m["generated"], m["tokens_sha256"]) for m in metrics]
        require(trace[-1] == trace[-2], "retry token drift")
        pairs.append(trace)
    for idx, (left, right) in enumerate(zip(*pairs, strict=True)):
        require(left == right, f"greedy token drift at request {idx}: {left} vs {right}")
    require(any(m["mtp"]["steps"] for m in companion["metrics"]), "no verification")
    return pairs[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plain", type=Path)
    parser.add_argument("companion", type=Path)
    args = parser.parse_args()
    compared = compare(*(json.loads(p.read_text(encoding="utf8"))
                         for p in (args.plain, args.companion)))
    print(f"{len(compared)} identical sequences including retry")
