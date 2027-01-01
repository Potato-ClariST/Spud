"""Export expert histograms or throughput from digest-matched residency-v1 replays."""
import argparse
import csv
import json
from pathlib import Path
import sys

from verify_costs import summarize
from allocations import require

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_dflash as bench


def aggregate(samples):
    require(bool(samples), "empty verification sample")
    for sample in samples:
        summarize(sample)
        require("expert_runs" in sample, "replay must include expert-run histograms")

    def total(key):
        return sum(m[key] for m in samples)

    def cost(prefix):
        us = sum(k["gpu_us"] for m in samples for name, k in m["kernels"].items()
                 if name.startswith(prefix))
        return round(us / total("sampled_windows"), 1)

    result = dict(windows=total("windows"), sampled=total("sampled_windows"),
                  gu_us=cost(("window_gu", "routed_gu", "loan_gu")),
                  down_us=cost(("window_down", "routed_down", "loan_down")), all_us=cost(""),
                  logical_bytes=total("logical_bytes"), grouped_bytes=total("grouped_bytes"))
    if any("previous_mapped_bytes" in m for m in samples):
        require(all("previous_mapped_bytes" in m for m in samples), "mixed overlap coverage")
        previous, repeated = total("previous_mapped_bytes"), total("repeated_mapped_bytes")
        grouped = result["grouped_bytes"]
        result.update(previous_mapped_bytes=previous, repeated_mapped_bytes=repeated,
                      previous_window_overlap_pct=round(100 * repeated / grouped, 3) if grouped else None)
    for key in ("expert_runs", "mapped_runs", "pass_runs"):
        bins = zip(*(m[key] for m in samples), strict=True)
        for i, counts in enumerate(bins, 1):
            result[f"{key}_{i}"] = sum(counts)
    return result


def window_counts(stats):
    """Keep the intended prefix separate from the target calls actually reached."""
    require(bool(stats), "missing speculative decode rounds")
    bins = {}
    for name, total in (("planned_rows", "rounds"), ("passes_by_width", "verify_passes")):
        for sample in stats:
            counts = sample.get(name)
            require(isinstance(counts, list) and counts and all(type(n) is int and n >= 0 for n in counts)
                    and sum(counts) == sample[total], f"invalid {name}")
            if name == "passes_by_width":
                require(sum(i * n for i, n in enumerate(counts, 1)) == sample["verified_rows"],
                        "incorrect verified row count")
        for i, column in enumerate(zip(*(s[name] for s in stats), strict=True), 1):
            bins[f"{name}_{i}"] = sum(column)
    return bins


def read_run(folder, throughput=False, widths=False, cache_report=False):
    record = json.loads((folder / "diagnostic.json").read_bytes())
    mode = record["mode"]
    require(record["suite"] == bench.b.SUITE_DIGEST, "suite changed")
    if throughput:
        modes = ("shortlist", "adaptive", "fixed") + (("plain", "mtp") if cache_report else ())
        require(mode in modes and "scores" in record
                and "verify_costs" not in record, "expected a timed draft replay")
    else:
        require(record.get("verify_costs") and "scores" not in record, "expected a diagnostic replay")
    suite = bench.b.load_suite()
    ref = json.loads((bench.b.ROOT / "baseline.json").read_bytes())[record["manifest"]]
    log = folder / mode / "worker.log"
    rows = [json.loads(line[8:]) for line in log.read_text(encoding="utf8").splitlines()
            if line.startswith("Metrics ")]
    settings = bench.b.configuration(log, rows)
    require(settings == record["settings"], "diagnostic settings changed")
    enabled = "--window-cache" in record["command"]
    scores = bench.evaluate(suite, ref, mode, settings, record["digests"], rows, enabled)
    if throughput:
        require(all(not m.get("verify_costs") for m in rows), "instrumented timing")
        require(all(("window_cache" in m) == enabled for m in rows), "unexpected cache coverage")
        scores.update(all=bench.score(mode, rows[1:]), first_long=bench.score(mode, rows[1:2]))
        timed = list(zip(suite["order"], rows, strict=True))[1:]
        for case, metrics in scores.items():
            if case == "all":
                selected = rows[1:]
            elif case == "first_long":
                selected = rows[1:2]
            else:
                names = bench.b.GROUPS.get(case, (case,))
                selected = [m for name, m in timed if name in names]
            require(len(selected) == metrics["requests"], "inconsistent timed group")
            cache = metrics.pop("window_cache", {})
            if cache_report:
                yield dict(pack=ref["pack"], run=folder.name, mode=mode, exe_sha256=record["executable"],
                           case=case, cache=int(enabled),
                           **{k: round(metrics[k], 6) if k in metrics else None for k in (
                               "requests", "tokens", "decode_tps", "ttft_s", "total_s",
                               "mapped_mb_per_token", "target_passes", "rows_per_token",
                               "verify_ms_per_token", "draft_ms_per_token")},
                           **{k: cache.get(k) for k in ("hits", "fills", "hit_bytes", "written_bytes")})
                continue
            metrics.update(cache)
            stats = [m["dflash2"] for m in selected]
            if widths:
                metrics.update(window_counts(stats))
            metrics.update(refresh_uploads=sum(s["refreshed"] for s in stats),
                           refresh_ms_per_token=1000 * sum(s["refresh_s"] for s in stats) / metrics["tokens"])
            yield dict(pack=ref["pack"], run=folder.name, mode=mode, exe_sha256=record["executable"],
                       case=case, **{key: round(value, 6) if value is not None else None
                                     for key, value in metrics.items()
                                     if key != "accepted_prefix"})
        return
    pairs = list(zip(suite["order"], rows, strict=True))[1:]
    require(all(m["verify_costs"]["interval"] == record["verify_costs"] for _, m in pairs),
            "inconsistent verification sampling")
    tasks = {name: (name,) for name, _ in pairs}
    tasks.update(bench.b.GROUPS)
    for key, names in tasks.items():
        samples = [m["verify_costs"] for task, m in pairs if task in names]
        yield dict(pack=ref["pack"], run=folder.name, mode=mode, exe_sha256=record["executable"],
                   interval=record["verify_costs"], case=key, **aggregate(samples))


def same_answers(folders):
    """Runs of one pack are comparable only if they generated the same text.
    Each prompt kernel mode has its own set of valid answers."""
    first = {}
    for folder in folders:
        record = json.loads((folder / "diagnostic.json").read_bytes())
        folder0, digests = first.setdefault(record["manifest"], (folder, record["digests"]))
        require(record["digests"] == digests, f"{folder} and {folder0} generated different answers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="bench_dflash --verify-costs output directories")
    parser.add_argument("--throughput", action="store_true",
                        help="recompute timed DFlash2 scores instead of instrumented histograms")
    parser.add_argument("--widths", action="store_true",
                        help="include planned rows and executed pass histograms in --throughput output")
    parser.add_argument("--cache-report", action="store_true",
                        help="export comparable plain, MTP and DFlash2 timings with cache counters")
    args = parser.parse_args()
    if args.cache_report and (args.widths or args.throughput):
        parser.error("--cache-report is a separate timing format")
    if args.widths and not args.throughput:
        parser.error("--widths requires --throughput")
    same_answers(args.runs)
    data = [row for run in args.runs for row in read_run(run, args.throughput or args.cache_report, args.widths, args.cache_report)]
    require(all(row.keys() == data[0].keys() for row in data), "incompatible histogram widths or counter coverage")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
