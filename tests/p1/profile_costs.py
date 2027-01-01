"""Check a synchronized resident profile offline. Export costs without prompts or paths."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from allocations import counts, require


def time_us(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid timer")
    return value


def totals(records):
    rows = list(records)
    return {key: math.fsum(time_us(row[key]) for row in rows) for key in ("submit_us", "sync_us")}


def check_times(expected, actual):
    for key in ("submit_us", "sync_us"):
        require(math.isclose(time_us(expected[key]), actual[key], abs_tol=1e-6), "time counted twice or missing")


def phase_costs(phase, capacity):
    layers = list(phase["operators"].values())
    groups = phase["kernel_costs"]
    check_times(totals(m for layer in layers for m in layer.values()), totals(groups.values()))
    costs = {}
    for name, group in groups.items():
        kernels = group["kernels"]
        calls = sum(counts(row, "launches")["launches"] for row in kernels.values())
        require(calls > 0 and calls == group["launches"], "launch count mismatch")
        check_times(group, totals(kernels.values()))
        operations = []
        for symbol, kernel in kernels.items():
            n = kernel["launches"]
            require(n > 0, "empty kernel")
            elapsed = kernel["submit_us"] + kernel["sync_us"]
            operations.append(dict(kernel=symbol, launches=n, total_us=round(elapsed, 3),
                                   mean_us=round(elapsed/n, 3)))
        costs[name] = dict(launches=calls, submit_us=round(group["submit_us"], 3),
                           sync_us=round(group["sync_us"], 3),
                           operations=sorted(operations, key=lambda op: -op["total_us"]))

    staging = counts(phase["staging"], "samples uploaded_bytes ring_bytes peak_held_bytes peak_pending_copy_bytes")
    require(staging["ring_bytes"] == (capacity if staging["samples"] else 0)
            and staging["peak_pending_copy_bytes"] <= staging["peak_held_bytes"] <= staging["ring_bytes"],
            "staging exceeds reservation")
    for key in ("stream.stage", "stream.wait_ready"):
        events = [layer[key] for layer in layers if key in layer]
        require(sum(row["calls"] for row in events) == staging["samples"]
                and sum(row["bytes"] for row in events) == staging["uploaded_bytes"],
                "staging counters or transfer waits missing")
        staging[key.split(".")[1] + "_host_us"] = round(math.fsum(time_us(row["host_us"]) for row in events), 3)
    return dict(tokens=phase["tokens"], staging=staging, kernel_costs=costs)


def prompt_totals(phase):
    fields = "packs consumers input_elements input_bytes packed_bytes max_scratch_bytes"
    result = counts(phase["q8_prompt"], fields)
    tiles = phase.get("q8_tiles", [])
    sums = dict.fromkeys(result, 0)
    for tile in tiles:
        q = counts(tile, fields + " rows saved_packs saved_input_bytes saved_packed_bytes")
        rows = q["rows"]
        require(rows > 1 and q["consumers"] == q["packs"] + q["saved_packs"]
                and q["saved_packs"] <= 2 * q["packs"]
                and q["input_elements"] == rows * 2048 * q["packs"]
                and q["max_scratch_bytes"] == ((rows + 64) * 64 * 36 if q["packs"] else 0),
                "invalid tile packing")
        for prefix in ("", "saved_"):
            n = q[prefix + "packs"] * rows
            require(q[prefix + "input_bytes"] == n * 2048 * 4 and q[prefix + "packed_bytes"] == n * 64 * 36,
                    "invalid tile packing traffic")
        for key in sums:
            sums[key] = max(sums[key], q[key]) if key == "max_scratch_bytes" else sums[key] + q[key]
    require(sums == result and sum(t["rows"] for t in tiles) <= phase["tokens"], "tile totals mismatch")
    return dict(result, saved_packs=result["consumers"] - result["packs"])


def verify(report):
    p = report["profile"]
    require(p["sync_kernels"] is True and p["sync_groups"] is False and report["timing"]["diagnostic"],
            "use resident --profile-ops")
    plan = report["placement"]
    phases = {name: phase_costs(p[name], plan["reserve"]["expert_staging"]) for name in ("prefill", "decode")}
    for name, phase in phases.items():
        phase["q8_prompt"] = prompt_totals(p[name])
    stream = report["stream"]
    require(stream and stream["transfers"] == sum(r["staging"]["samples"] for r in phases.values())
            and stream["weight_bytes"] <= sum(r["staging"]["uploaded_bytes"] for r in phases.values()),
            "stream traffic mismatch")
    return dict(schema=1, scope="Synchronized HIP diagnostics. Host times include runtime overhead.",
                ctx=report["ctx"], gpu_experts=plan["gpu_experts"], prefill_tile=plan["reserve"]["prefill_tile"],
                output_ids_sha256=hashlib.sha256(json.dumps(report["generated"]).encode()).hexdigest(), **phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = verify(json.loads(args.result.read_bytes()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
