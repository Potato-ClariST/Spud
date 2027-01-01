"""Recheck complete paired series and export only path-free measurement columns."""
import argparse
import csv
import json
import math
from pathlib import Path

from bench_phase_f import GATE, audit, series
from bench_residency import cache_enabled, common_settings
from report_sources import START, TURN, require


def sha(value):
    require(len(value) == 64 and all(c in "0123456789abcdef" for c in value), "invalid hash")
    return value


def everyday(folder, kind):
    """Export checked automatic or sampled trials without model or worker paths."""
    rows = [json.loads(line) for line in (folder / "runs.jsonl").read_text(encoding="utf8").splitlines()]
    require(len(rows) >= 6, "incomplete trial")
    ref = rows[0]
    # A cache trial turns it off for A and on for B. Nothing else may differ.
    trial = False
    if kind == "residency":
        marks = [r.get("cache_trial") for r in rows]
        require(all(m is marks[0] for m in marks), "mixed trials")
        # Older records do not say what they are.
        trial = any(r["window_cache"] != ref["window_cache"] for r in rows) if marks[0] is None else marks[0]
    varied = ("window_cache",) if trial else ()
    binaries = {}
    for key, r in zip(series(len(rows) // 2), rows, strict=True):
        pair, side = key
        require(key == (r["pair"], r["side"]), "wrong order")
        digest = sha(r["executable" if kind == "residency" else "binary_sha256"])
        require(digest == binaries.setdefault(side, digest), "binary changed mid-series")
        base = dict(pair=pair, side=side, binary_sha256=digest)
        if kind == "residency":
            require(common_settings(r, varied) == common_settings(ref, varied), "settings changed during trial")
            for field in ("manifest", "suite", "digests"):
                require(r[field] == ref[field], f"{field} changed during trial")
            require(r["window_cache"] == (side == "B" if trial else ref["window_cache"])
                    == cache_enabled(r["settings"], ["--window-cache"] * r["window_cache"]),
                    "window cache differs from its arm")
            for name in ("code", "long", "short", "all"):
                score = r["scores"][name]
                require(score["intervals"] == ref["scores"][name]["intervals"], "intervals changed")
                values = {k: score[k] for k in ("intervals", "decode_tps", "ttft_s", "total_s", "mapped_mb")}
                require(all(math.isfinite(x) for x in values.values()), "invalid score")
                yield dict(**base, manifest=sha(r["manifest"]), experts=int(r["settings"]["gpu_experts"]),
                           window_cache=int(r["window_cache"]), group=name, **values)
        else:
            for name in ("warm", "en-story", "hk-story", "en-reason", "hk-reason"):
                t = r["turns"][name]
                require(t["digest"] == ref["turns"][name]["digest"], "response changed")
                values = {k: t[k] for k in ("prompt", "generated", "ttft_s", "prefill_tps", "decode_tps",
                                            "total_s", "mapped_bytes", "mapped_triples")}
                require(all(math.isfinite(x) for x in values.values()), "invalid measurement")
                yield dict(**base, case=name, reply_sha256=sha(t["digest"]), **values)


def export(folder):
    rows = [json.loads(line) for line in (folder / "runs.jsonl").read_text(encoding="utf8").splitlines()]
    summary = audit(rows, len(rows) // 2)
    require(summary == json.loads((folder / "summary.json").read_bytes()), "invalid summary")
    for side in "AB":
        flags = {tuple(r["flags"]) for r in rows if r["side"] == side}
        require(len(flags) == 1 and next(iter(flags))[:2] == GATE, "inconsistent launch flags")
    for row in rows:
        require(row["source"] in ("gguf", "v2") and row["mode"] in ("mtp-2", "off"), "unknown workload")
        digest = sha(row["binary_sha256"])
        flags = row["flags"][2:]
        require(all(s.isdecimal() or (s.startswith("--") and s[2:].replace("-", "").isalnum())
                    for s in flags), "invalid switch")
        for phase in ("cold", "retry"):
            t = row[phase]
            require(t["min_dxgi_margin"] > 0 and t["min_host_free"] >= 2048 << 20, "memory pressure")
            metrics = {k: row[k] for k in START}
            metrics.update({k: t[k] for k in TURN if k != "prefill_tps" or phase == "cold"})
            require(all(math.isfinite(x) for x in metrics.values()), "invalid measurement")
            yield dict(pair=row["pair"], side=row["side"], mode=row["mode"], source=row["source"],
                       flags=" ".join(flags), binary_sha256=digest, phase=phase,
                       cached=t["cached"], generated=t["generated"], sha256=t["sha256"],
                       min_host_free=t["min_host_free"], min_dxgi_margin=t["min_dxgi_margin"],
                       **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=("rust", "chat", "residency"), default="rust")
    args = parser.parse_args()
    rows = [dict(series=i, **r) for i, path in enumerate(args.series, 1)
            for r in (export(path) if args.kind == "rust" else everyday(path, args.kind))]
    with args.out.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
