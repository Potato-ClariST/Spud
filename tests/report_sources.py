"""Audit and summarize matched Round 4B runs without exporting paths or prompts."""
import argparse
import json
from pathlib import Path
import statistics

from bench_sources import COMMON, aggregate, answer, check, require, require_recorded

BASELINE = ("2db6281811c423da997cba57ff0443b0fa542ce25bd7440948d724fd02adc11d", 2416)
START = ("ready_s", "verify_s", "load_s", "weights_s", "min_gbps")
TURN = ("ttft_s", "prefill_tps", "decode_tps", "total_s", "prefill_ple_wait_s",
        "mapped_bytes", "mapped_triples")
MTP = ("delivered_per_round", "verify_s", "draft_s")


def pairs(count):
    for mode in ("mtp-2", "off"):
        for pair in range(count):
            order = ("gguf", "v2") if pair % 2 else ("v2", "gguf")
            for source in order:
                yield mode, source, f"{mode}-{pair + 1}-{source}"


def paired(rows):
    """Report directional consistency alongside the unpaired range."""
    out = {}
    for v, g in zip(rows[::2], rows[1::2], strict=True):
        if v["source"] != "v2":
            v, g = g, v
        mode = v["mode"]
        fields = TURN + (MTP if mode == "mtp-2" else ())
        if "ple_pages" in v["cold"]:
            fields += ("ple_pages", "ple_work_s", "ple_lane_s")
        for phase in ("startup", "cold", "retry"):
            startup = phase == "startup"
            for key in (START if startup else fields):
                a = (v if startup else v[phase])[key]
                b = (g if startup else g[phase])[key]
                # A null rate is not a zero or a successful comparison.
                require((a is None) == (b is None), f"missing {key}")
                if a is not None:
                    out.setdefault(f"{mode}/{phase}/{key}", []).append(b - a)
    return {key: dict(gguf_minus_v2=delta, median=statistics.median(delta),
                      positive=sum(x > 0 for x in delta), negative=sum(x < 0 for x in delta))
            for key, delta in out.items()}


def audit(rows):
    require(len(rows) >= 20 and len(rows) % 4 == 0, "incomplete paired matrix")
    require(len({row["binary_sha256"] for row in rows}) == 1, "mixed binaries")
    # Preserve physical run order in the report. Extensions add both modes
    # after the initial series, so check alternation per mode independently.
    ordered = [row for mode in ("mtp-2", "off") for row in rows if row["mode"] == mode]
    require(all(rows[i]["mode"] == rows[i + 1]["mode"] for i in range(0, len(rows), 2)),
            "interrupted pair")
    for index, (row, expected) in enumerate(zip(ordered, pairs(len(rows) // 4), strict=True)):
        require((row["mode"], row["source"], row["label"]) == expected, "incorrect order")
        check(ordered[:index], row)
        require(answer(row["cold"]) == answer(row["retry"]), "cached retry drift")
        if row["mode"] == "mtp-2":
            require(answer(row["cold"]) == BASELINE, "MTP-2 fixture drift")
        for name, cached in (("cold", 0), ("retry", 69998)):
            t = row[name]
            require(t["cached"] == cached and t["min_dxgi_margin"] > 0 and t["min_host_free"] >= 2048 << 20,
                    "cache count or live memory guard")
            if row["mode"] == "mtp-2":
                require(len(t["accepted"]) == 3 and sum(t["accepted"]) > 0, "invalid MTP-2 histogram")
    # Records from before the FP16 prompt kernels ran with COMMON.
    flags = [row.get("common", COMMON) for row in rows]
    require(all(f == flags[0] for f in flags), "mixed launch flags")
    return dict(schema=1, flags=flags[0], pairs_per_mode=len(rows) // 4,
                runs=rows, summary=aggregate(rows), paired=paired(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.runs.read_text(encoding="utf8").splitlines()]
    report = audit(rows)
    for row in rows:
        log = args.runs.parent / row["label"] / "worker.log"
        turns = [json.loads(line[8:]) for line in log.read_text(encoding="utf8").splitlines()
                 if line.startswith("Metrics ")]
        require(len(turns) == 3, "expected warmup, cold and retry")
        require_recorded(log)
        for name, turn in zip(("cold", "retry"), turns[1:], strict=True):
            values = row[name]
            require(values["total_s"] == turn["total_s"] and values["cached"] == turn["cached"],
                    "turn does not match worker log")
            jobs = turn["prefill_ple_jobs"]
            values["ple_pages"] = turn["prefill_ple_pages"]
            values["ple_work_s"] = sum(job["work_s"] for job in jobs)
            values["ple_lane_s"] = sum(job["lanes_s"] for job in jobs)
    report = audit(rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for key, result in report["paired"].items():
        print(key, "median", round(result["median"], 6), "+", result["positive"], "-", result["negative"])
