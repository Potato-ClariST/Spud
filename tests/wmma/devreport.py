"""Summarize development data, without reading acceptance inputs or applying quality thresholds."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import re

from report import dispatch as confirm_dispatch, write


def inputs(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def results(folder):
    groups = defaultdict(dict)
    for row in inputs(folder/"results.csv"):
        arm = groups[row["arm"]]
        if row["task"] in arm:
            raise ValueError("duplicate development input")
        arm[row["task"]] = row
    for arm, tests in groups.items():
        log = (folder/arm/"live"/"worker.log").read_text(encoding="utf-8", errors="replace")
        dispatch = set(re.findall(r"WMMA trial dispatch (draft|verify) ", log))
        expected = {"both": {"draft", "verify"}, "draft": {"draft"}, "verify": {"verify"}}.get(arm, set())
        settings = json.loads((folder/arm/"settings.json").read_text(encoding="utf8"))
        valid_role = expected == dispatch
        if settings.get("code_probe"):
            valid_role = confirm_dispatch(dict(window_fp8=settings["window"], code_probe=settings["code_probe"]),
                                          log)["dispatch_confirmed"]
        refs = ["plain"] if arm in ("plain", "mtp", "base", "repeat") else ["base", "plain"]
        for ref in refs:
            for task, x in tests.items():
                y = groups[ref][task]
                if x["input_sha256"] != y["input_sha256"] or x["prompt"] != y["prompt"]:
                    raise ValueError("different development input")
                valid = x["valid"] == y["valid"] == "True" and valid_role
                sampling, category, lang = task.split("-")
                equal = (x["tokens_sha256"] == y["tokens_sha256"]
                         if "N/A" not in (x["tokens_sha256"], y["tokens_sha256"]) else None)
                yield dict(arm=arm, reference=ref, valid=valid, dispatch=",".join(sorted(dispatch)) or "off",
                           sampling=sampling, task=category, lang=lang, correct=x["correct"],
                           reference_correct=y["correct"], exact_ids=equal,
                           exact_channels=x["channels_sha256"] == y["channels_sha256"],
                           prompt=x["prompt"], generated=x["generated"], finish=x["finish"],
                           proposed=x["proposed"], accepted=x["accepted"])


def numeric(root):
    for file in sorted((root/"dev-qwen").glob("scores-*.json")) + [root/"dev-muse"/"quality.json"]:
        if not file.exists():
            continue
        raw = json.loads(file.read_text(encoding="utf-8"))
        route = raw.get("routing", {})
        yield dict(run=file.parent.name + "/" + file.stem, positions=raw["targets"], vocab=raw["vocab"],
                   nan_inf=raw["nonfinite"], reference_sha256=raw["reference_sha256"],
                   trial_sha256=raw["trial_sha256"], reference_ppl=raw.get("reference_ppl"),
                   trial_ppl=raw.get("trial_ppl"),
                   max_abs=raw.get("max_abs", {}).get("max"), max_rel_l2=raw.get("rel_l2", {}).get("max"),
                   min_cosine=raw.get("cosine", {}).get("min"), kl_nat=raw.get("kl", {}).get("mean"),
                   top1=raw.get("top1", {}).get("mean"), top5=raw.get("top5_overlap", {}).get("mean"),
                   route_count=route.get("assignments"), route_top1=route.get("top1"),
                   route_top8=route.get("mean_overlap"), route_same_set=route.get("exact_set"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--label", default="tasks-dev")
    args = ap.parse_args()
    rows = list(results(args.root/args.label))
    name = "tasks-comparisons.csv" if args.label == "tasks-dev" else args.label + "-comparisons.csv"
    write(args.root/name, rows)
    write(args.root/"numeric-development.csv", list(numeric(args.root)))
    for arm, ref in dict.fromkeys((r["arm"], r["reference"]) for r in rows):
        pool = [r for r in rows if r["arm"] == arm and r["reference"] == ref]
        valid = [r for r in pool if r["valid"]]
        if len(valid) != len(pool):
            print("invalid", arm, len(pool)-len(valid))
        print(arm, "vs", ref, "valid", len(valid), "correct", sum(r["correct"] == "True" for r in valid),
              "greedy IDs", sum(r["exact_ids"] is True for r in valid if r["sampling"] == "greedy"),
              "accepted/proposed", [sum(int(r[k]) for r in valid if r[k] != "N/A")
                                    for k in ("accepted", "proposed")])


if __name__ == "__main__":
    main()
