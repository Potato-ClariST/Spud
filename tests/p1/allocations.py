"""Check a Qwen4 --check-bandwidth replay and publish only allocation numbers and hashes."""
import argparse
import json
import math
from pathlib import Path
import re

MIB = 1 << 20
ROW_BYTES = (2048 + 256 + 8 * 2048 + 16) * 4
MUTABLE = 30 * 32 * 128 * 128 * 4 + (30 * 3 + 9) * 8192 * 4 + 10 * 512
METRICS = ("gpu_allocated host_experts peak_dxgi min_host_free min_dxgi_margin "
           "peak_working_set peak_commit host_headroom")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def counts(obj, names):
    out = {name: obj[name] for name in names.split()}
    require(all(type(n) is int and 0 <= n < (1 << 64) - 1 for n in out.values()),
            "invalid or unobserved counter")
    return out


def transfers(record, tile):
    # The worker emits the measurements only after checking each copy round trip.
    require(record["warmup"] == 1 and record["samples"] == 3, "unexpected transfer samples")
    result = {}
    for key, rows in (("small", 1), ("large", min(tile, 128 * MIB // ROW_BYTES))):
        case = record[key]
        require(rows > 0 and case.get("rows") == rows and case.get("bytes") == rows * ROW_BYTES,
                "missing transfer batch")
        result[key] = {"rows": rows, "bytes": rows * ROW_BYTES}
        for path in ("cpu_pinned_scan", "pinned_h2d", "pinned_d2h"):
            rates = [case[path][k + "_gb_s"] for k in ("min", "median", "max")]
            require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in rates)
                    and rates == sorted(rates), "invalid transfer samples")
            result[key][path + "_median_gb_s"] = rates[1]
    return result


def prompt_cost(row):
    raw = row["q8_prompt"]
    q = counts(raw, "packs consumers saved_packs input_elements input_bytes packed_bytes "
                    "saved_input_bytes saved_packed_bytes max_scratch_bytes")
    packs, saved = q["packs"], q["saved_packs"]
    require(q["consumers"] == packs + saved and saved <= 2 * packs, "invalid Q8 consumer count")
    require(q["input_elements"] * 4 == q["input_bytes"], "invalid FP32 pack input")
    for prefix, calls in (("", packs), ("saved_", saved)):
        rows, rem = divmod(q[prefix + "input_bytes"], 2048 * 4)
        require(not rem and 2 * calls <= rows <= row["prefill_tile"] * calls
                and q[prefix + "packed_bytes"] == rows * 64 * 36, "invalid Q8 pack traffic")
    scratch = q["max_scratch_bytes"]
    if packs:
        largest, rem = divmod(scratch, 64 * 36)
        require(not rem and 2 <= largest - 64 <= row["prefill_tile"]
                and q["input_elements"] <= (largest - 64) * 2048 * packs, "invalid Q8 scratch")
    else:
        require(scratch == 0, "unused scratch counted")
    require(row["prompt"] - row["cached"] > 1 or packs == 0, "single-row prompt reused stale counters")
    require(type(raw["sharing_enabled"]) is bool and (raw["sharing_enabled"] or not saved),
            "invalid sharing policy")
    us = raw["pack_host_us"]
    require(type(us) in (int, float) and math.isfinite(us) and us >= 0 and (packs or us == 0),
            "invalid pack timing")
    return dict(q, pack_host_us=us, sharing_enabled=raw["sharing_enabled"])


def verify(data, lines):
    def records(prefix, expected):
        rows = [json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]
        require(len(rows) == expected, "missing or duplicate " + prefix.strip())
        return rows

    hashes = {key: data[key] for key in ("binary_sha256", "request_sha256")}
    require(all(re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values()), "invalid evidence hash")
    snapshot, = records("Startup allocations ", 1)
    require(type(snapshot["schema"]) is int and snapshot["schema"] == 1 and snapshot["scope"] == "post_load"
            and snapshot["units"] == "bytes", "unexpected allocation snapshot")
    r = counts(snapshot["reserved"], "gpu_required host_required server_overhead host_with_server "
               "host_scratch ple_cache_and_staging expert_staging")
    r.update(counts({"host_staging": r["expert_staging"], **snapshot["reserved"]}, "host_staging"))
    o = counts(snapshot["owners"], "gpu_fixed host_experts mapped_experts pageable_experts "
               "mapped_mailbox mapped_routing pinned_exchange pinned_staging mapped_total "
               "pinned_only pinned_total")
    o.update(counts({"pageable_exchange": 0, **snapshot["owners"]}, "pageable_exchange"))
    require(not (o["pinned_exchange"] and o["pageable_exchange"]), "mixed exchange ownership")
    exchange = o["pinned_exchange"] + o["pageable_exchange"]
    live = counts(snapshot["observed"], "dxgi_used dxgi_budget host_free working_set private_bytes "
                  "process_peak_working_set process_peak_commit")
    require(o["gpu_fixed"] == r["gpu_required"] > 0, "fixed GPU mismatch")
    require(o["host_experts"] == o["mapped_experts"] + o["pageable_experts"], "expert mismatch")
    require(o["mapped_total"] == o["mapped_experts"] + o["mapped_mailbox"] + o["mapped_routing"],
            "mapped subtotal mismatch")
    require(o["pinned_only"] == o["pinned_exchange"] + o["pinned_staging"]
            and o["pinned_total"] == o["mapped_total"] + o["pinned_only"], "pinned subtotal mismatch")
    require(o["pinned_staging"] == r["host_staging"] <= r["expert_staging"]
            and bool(r["host_staging"]) == bool(r["expert_staging"])
            and o["pinned_total"] - o["mapped_experts"] + o["pageable_exchange"] <= r["host_scratch"],
            "staging mismatch")
    require(r["host_required"] == o["host_experts"] + r["host_scratch"] + r["ple_cache_and_staging"]
            and r["host_with_server"] == r["host_required"] + r["server_overhead"], "host budget mismatch")
    require(live["dxgi_used"] <= live["dxgi_budget"], "post-load DXGI guard failed")
    peaks = (live["process_peak_working_set"], live["process_peak_commit"])
    require(peaks[0] >= live["working_set"] and peaks[1] >= live["private_bytes"], "invalid process peaks")

    out = dict(schema=1, units="bytes", **hashes, reserved=r, owners=o, post_load=live)
    for name, row in zip(("cold", "retry"), records("Metrics ", 2)):
        m = counts(row, METRICS)
        require(m == counts(data[name], METRICS), "memory metrics differ from result")
        require(m["gpu_allocated"] == o["gpu_fixed"] and m["host_experts"] == o["host_experts"],
                "request allocation mismatch")
        require(min(m["min_host_free"], live["host_free"]) >= m["host_headroom"], "host guard failed")
        # DXGI budgets change between samples. Only the process peak counters are monotonic.
        require(m["peak_dxgi"] > 0 and m["peak_working_set"] >= peaks[0]
                and m["peak_commit"] >= peaks[1], "invalid request peaks")
        peaks = (m["peak_working_set"], m["peak_commit"])
        require(type(row["elastic"]) is bool and row["elastic"] is data[name]["elastic"]
                and r["server_overhead"] == MUTABLE + 128 * MIB + row["elastic"] * (3 * MIB + 65536),
                "server overhead mismatch")
        require(type(row["prefill_tile"]) is int and row["prefill_tile"] == data[name]["prefill_tile"]
                and exchange == row["prefill_tile"] * ROW_BYTES, "exchange size mismatch")
        if "q8_prompt" in row or "q8_prompt" in data[name]:
            require(all(row.get(k) == data[name].get(k) for k in ("prompt", "cached", "q8_prompt")),
                    "pack counters differ from result")
            m["q8_prompt"] = prompt_cost(row)
        out[name] = m
    require(("q8_prompt" in out["cold"]) == ("q8_prompt" in out["retry"]), "incomplete pack counters")
    require(out["cold"]["host_headroom"] == out["retry"]["host_headroom"], "headroom changed")
    transfer, = records("Startup transfers ", 1)
    if o["pageable_exchange"]:
        require(transfer == {"status": "unknown", "reason": "pageable_exchange"},
                "pageable exchange cannot report pinned rates")
        out["transfers"] = transfer
    else:
        out["transfers"] = transfers(transfer, o["pinned_exchange"] // ROW_BYTES)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.result.read_text(encoding="utf-8"))
    lines = args.result.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    summary = verify(data, lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
