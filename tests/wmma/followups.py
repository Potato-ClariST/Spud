"""Generate a second schedule for prespecified extra pairs. Never change measured observations."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

from replay import load, save
from report import PRIMARY

SIDES = {"Auto": "ab", "Strata DFlash-2 / Spud Auto": "cb",
         "DFlash-2": "cd", "Spud N-gram / tlwu Q8": "bd"}


def generate(original, results, extra=(4, 5)):
    if len(extra) != 2 or extra[0] % 2 or extra[1] != extra[0]+1:
        raise ValueError("use consecutive BA then AB")
    todo = defaultdict(set)
    for item in results:
        if item["metric"] not in PRIMARY:
            continue
        n = int(item["n"])
        if n >= 5 or (n >= 3 and str(item.get("extend")) != "True"):
            continue
        # Missing observations are retained. One extra cycle does not turn
        # an unknown mode or a failed answer into evidence of superiority.
        comparison = item["comparison"]
        schedule = None if comparison in SIDES else comparison
        for side in SIDES.get(comparison, "ab"):
            todo[schedule, item["variant"], side].add(item["task"])
    cases = {}
    for index, source in zip(extra, (2, 1)):
        for key, original_case in original["cases"].items():
            if original_case.get("pair") != source:
                continue
            c = original_case
            wanted = todo[c.get("comparison") or None, c["variant"], c["side"]]
            tasks = [t for t in c["tasks"] if t in wanted]
            if tasks:
                new_name = f"extra{index}-{key}"
                cases[new_name] = dict(c, tasks=tasks, pair=index)
    return dict(original, cases=cases)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pairs", type=Path)
    args = ap.parse_args()
    original = load(args.manifest)
    if args.out.exists() or args.out.resolve().parent != args.manifest.resolve().parent:
        ap.error("choose a new filename alongside the input manifest")
    incomplete = [key for key in original["cases"] if not (args.manifest.parent/key/"elapsed.json").exists()]
    if incomplete:
        ap.error(f"finish the initial runs first: {incomplete}")
    with (args.pairs or args.manifest.parent/"pairs.csv").open(encoding="utf8", newline="") as stream:
        result = generate(original, list(csv.DictReader(stream)))
    save(args.out, result)
    print(len(result["cases"]), "sessions", sum(len(c["tasks"]) for c in result["cases"].values()), "tasks")


if __name__ == "__main__":
    main()
