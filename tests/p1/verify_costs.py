"""Summarize Qwen4 serve --verify-costs logs without exporting prompts or paths."""
import argparse
import json
import math
from pathlib import Path

from allocations import counts, require
from profile_costs import time_us


def summarize(v):
    fields = ("windows rows sampled_windows interval clock_khz invalid_times skipped_launches "
              "logical_bytes grouped_bytes mapped_routes mapped_groups")
    result = counts(v, fields)
    n = v["sampled_windows"]
    require(v["interval"] > 0 and v["clock_khz"] > 0 and n > 0
            and n == 1 + (v["windows"] - 1) // v["interval"]
            and 2 * v["windows"] <= v["rows"] <= 8 * v["windows"], "invalid sample coverage")
    require(v["invalid_times"] == v["skipped_launches"] == 0, "incomplete timing sample")
    kernels = v["kernels"]
    # Historical logs used three-token groups. Check the kernel geometry
    # independently of the number of rows proposed by the drafter.
    tile = v.get("group_rows", 3)
    require(tile in (3, 4), "invalid verifier group width")
    result["group_rows"] = tile
    for actual, logical in (("grouped_bytes", "logical_bytes"), ("mapped_groups", "mapped_routes")):
        require(v[actual] <= v[logical] <= tile * v[actual], "invalid reuse factor")

    if "repeated_mapped_bytes" in v or "previous_mapped_bytes" in v:
        require("previous_mapped_bytes" in v and "repeated_mapped_bytes" in v,
                "incomplete previous-window counters")
        result.update(counts(v, "previous_mapped_bytes repeated_mapped_bytes"))
        previous, repeated = v["previous_mapped_bytes"], v["repeated_mapped_bytes"]
        require(repeated <= previous <= v["grouped_bytes"]
                and (v["windows"] > 1 or previous == 0), "invalid previous-window overlap")
        result["previous_window_overlap_pct"] = (
            round(100 * repeated / v["grouped_bytes"], 3) if v["grouped_bytes"] else None)

    # Older logs reported only the mapped ranks. Keep their summaries readable.
    if "expert_routes" in v or "expert_groups" in v:
        result.update(counts(v, "expert_routes expert_groups"))
        routes, groups = v["expert_routes"], v["expert_groups"]
        require(routes == v["rows"] * 40 * 8 and 0 < groups <= routes <= tile * groups
                and v["mapped_groups"] <= groups and v["mapped_routes"] <= routes
                and groups - v["mapped_groups"] <= routes - v["mapped_routes"]
                <= tile * (groups - v["mapped_groups"]), "invalid expert residency totals")
        result["resident_route_pct"] = round(100 * (1 - v["mapped_routes"] / routes), 3)
        result["resident_group_pct"] = round(100 * (1 - v["mapped_groups"] / groups), 3)
        result["mapped_bytes_per_window"] = round(v["grouped_bytes"] / v["windows"], 1)
    if any(key in v for key in ("expert_runs", "mapped_runs", "pass_runs")):
        # Index i counts experts serving exactly i+1 rows. The all-pass
        # distribution can cross a four-column kernel tile boundary.
        for key, bins, count, uses in (
            ("expert_runs", tile, "expert_groups", "expert_routes"),
            ("mapped_runs", tile, "mapped_groups", "mapped_routes"),
            ("pass_runs", 8, None, "expert_routes"),
        ):
            hist = v.get(key)
            require(isinstance(hist, list) and len(hist) == bins
                    and all(type(x) is int and x >= 0 for x in hist), "invalid run histogram")
            require(uses in v and sum(i * c for i, c in enumerate(hist, 1)) == v[uses]
                    and (count is None or sum(hist) == v[count]), "inconsistent run totals")
            result[key] = hist
        require(all(m <= e for m, e in zip(v["mapped_runs"], v["expert_runs"], strict=True))
                and sum(v["pass_runs"]) <= v["expert_groups"], "inconsistent run subsets")
    total = math.fsum(time_us(row["gpu_us"]) for row in kernels.values())
    require(total > 0 and kernels["decode_top8"]["calls"] == 40 * n, "missing router sample")
    expected = {k for k in kernels if k.startswith(("window_gu", "window_down", "routed_gu",
                                                   "routed_down", "loan_gu", "loan_down"))}
    require(expected == v["projections"].keys(), "missing projection samples")
    for name, bins in v["projections"].items():
        require(sum(counts(b, "calls")["calls"] for b in bins.values()) == kernels[name]["calls"]
                and math.isclose(math.fsum(time_us(b["gpu_us"]) for b in bins.values()),
                                 kernels[name]["gpu_us"], abs_tol=1e-6), "projection totals differ")

    result["gpu_us_per_window"] = round(total / n, 3)
    result["marker_us_per_window"] = round(time_us(v["marker_us"]) / n, 4)
    result["kernels"] = []
    for name, row in sorted(kernels.items(), key=lambda pair: -pair[1]["gpu_us"]):
        calls = counts(row, "calls")["calls"]
        require(calls > 0, "empty kernel sample")
        result["kernels"].append(dict(kernel=name, calls=calls,
                                      mean_us=round(row["gpu_us"] / calls, 3),
                                      us_per_window=round(row["gpu_us"] / n, 3),
                                      share_pct=round(row["gpu_us"] * 100 / total, 3)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    found = False
    with args.log.open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("Metrics "):
                probe = json.loads(line[8:]).get("verify_costs")
                if probe and probe["windows"]:
                    print(json.dumps(summarize(probe)))
                    found = True
    require(found, "no sampled verification windows")


if __name__ == "__main__":
    main()
