"""CPU-only per-request checks for a completed fixed K/V diagnostic."""
import argparse
from collections import Counter
import json
from pathlib import Path

from kv_runtime import trace_calls
from evaluate import load, sha, write
from shared.publish import check, check_request, read


def batches(trace, candidate):
    values = trace["batches"]
    check(bool(values) == candidate, "unexpected paired K/V launch")
    check(len(values) % 5 == 0, "partial layer set")
    chunks = []
    for i in range(0, len(values), 5):
        chunk = values[i:i+5]
        check(len(set(chunk)) == 1 and 9 <= chunk[0] <= 128, "inconsistent paired K/V batch")
        chunks.append(chunk[0])
    return chunks


def audit(path):
    plan = load(path / "plan.json")
    check(plan["stage"] == "fixed-diagnostic" and not plan["gate"], "expected diagnostic")
    check(sha(path.parent / "spud-shared.exe") == plan["exe_sha256"], "wrong binary")
    check(sha(Path(__file__).with_name("kv_runtime.py")) == plan["driver_sha256"], "driver changed")
    done = load(path / "done.json")
    baseline = path.parents[2] / "v35-local-short-v35-iq3s-q8-base/inputs.json"
    check(sha(baseline) == plan["inputs_sha256"], "reference inputs changed")
    reference = load(baseline)
    measured = list(read(path / "runs.csv"))
    check(len(measured) == 6, "missing or duplicated request")
    rows = []
    originals = {}
    for side in ("A", "B"):
        folder = path / side
        inputs = load(folder / "inputs.json")
        show = load(folder / "show.json")
        check(show["profile_status"] == "applied" and show["speculation"] == "dflash2", "profile")
        profile = path.parents[2] / "private/Spud/profiles/v2" / (show["profile_key"] + ".json")
        check(sha(profile) == plan["profile_sha256"], "changed profile")
        log = (folder / "live/worker.log").read_text(encoding="utf8").splitlines()
        trace = trace_calls(log)
        check(trace == load(folder / "kv-calls.json"), "changed launch trace")
        arm = [r for r in measured if r["side"] == side]
        check([r["task"] for r in arm] == list(inputs) == ["warm", "2k", "8k"], "task order")
        for row, launches in zip(arm, trace, strict=True):
            task = row["task"]
            data = load(folder / (task + ".json"))
            for key in ("ttft_s", "decode_tps", "delivered"):
                if task != "warm":
                    row[key] = (int if key == "delivered" else float)(row[key])
            check_request(folder, inputs[task], row)
            check(row["exe_sha256"] == plan["exe_sha256"] and row["status"] == "recorded", task)
            check(data["cached"] == 0 and launches["prompt"] == len(inputs[task]["ids"]), task)
            if side == "A":
                originals[task] = (inputs[task], data["worker"])
            source, ref = originals[task]
            check(inputs[task] == source == reference[task], "unmatched input")
            w = data["worker"]
            for key in ("greedy", "gpu_sampling", "ctx", "kv_k", "kv_v", "threads",
                        "gpu_experts", "prefill_tile", "speculation"):
                check(w[key] == ref[key], "different " + key)
            chunks = batches(launches, side == "B")
            check(len(chunks)*5 == int(row["paired_kv_calls"]), "launch count")
            spec = w["dflash2"]
            if task != "warm":
                check(w["greedy"] and w["speculation"] == "dflash2" and spec["verified_rows"] > 0
                      and spec["proposed"] > 0 and spec["verify_passes"] > 0, "no verification")
            rows.append(dict(side=side, task=task, prompt=launches["prompt"], calls=5*len(chunks),
                             batches=len(chunks), batch_histogram=json.dumps(Counter(chunks), sort_keys=True),
                             same_ids=w["tokens_sha256"] == ref["tokens_sha256"], slow=done["slow"],
                             proposed=spec["proposed"], accepted=spec["accepted"],
                             verify_passes=spec["verify_passes"], verified_rows=spec["verified_rows"],
                             input_sha256=row["input_sha256"], tokens_sha256=w["tokens_sha256"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = audit(args.trial.resolve())
    write(args.output, results)
    for r in results:
        print(r["side"], r["task"], r["calls"], r["batch_histogram"], r["same_ids"])
