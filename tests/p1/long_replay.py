"""Audit frozen Qwen4 UD parcel replays without starting a server or reading weights."""
import argparse
import json
import math
from pathlib import Path
import sys

import allocations
from allocations import require

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p0"))
import manifest

BASELINE = Path(__file__).resolve().parents[2] / "docs/results/p0-auto.json"
FP16_ROWS = 128  # HALF_ROWS of the engine. Longer tiles need no Q8 packs.


def verify_packing(row):
    # The worker checkpoints n-1 and uses a single prediction step for the
    # final prompt token. A one-row tail also bypasses the prompt kernels.
    rows = row["prompt"] - row["cached"] - 1
    tile = row["prefill_tile"]
    require(rows >= 0 and tile >= 2, "invalid prefill shape")
    full, tail = divmod(rows, tile)
    packed = [tile] * full + [tail] * (tail > 1)
    # Builds before the FP16 kernels do not name the ones they ran.
    kernels = row.get("prompt_kernels", "q8")
    require(kernels in ("q8", "fp16"), "unknown prompt kernels")
    if kernels == "fp16":
        packed = [n for n in packed if n < FP16_ROWS]
    tiles, packed_rows = len(packed), sum(packed)
    q = allocations.prompt_cost(row)
    # Specific to this fixture's ten attention triples and forty expert pairs.
    require(q["sharing_enabled"] and q["packs"] == 50 * tiles
            and q["consumers"] == 110 * tiles and q["saved_packs"] == 60 * tiles,
            "Qwen4 UD pack count mismatch")
    require(q["input_elements"] == 50 * packed_rows * 2048
            and q["saved_input_bytes"] == 60 * packed_rows * 2048 * 4,
            "Qwen4 UD packed row mismatch")
    peak = (max(packed) + 64) * 64 * 36 if tiles else 0
    require(q["max_scratch_bytes"] == peak, "unexpected scratch peak")


def verify(fixtures, results, cases):
    current = manifest.build(fixtures, results, cases)
    baseline = json.loads(BASELINE.read_bytes())
    diff = manifest.compare(baseline, current)
    output = {}
    for name in cases:
        # The packing below depends on the prompt kernels. The answers must not.
        require(set(diff["changed_fields"][name]) <= {"requested", "prompt_kernels"},
                f"{name} fixture, kernel or effective placement changed")
        path = results / f"{name}.json"
        raw = json.loads(path.read_bytes())
        lines = path.with_suffix(".log").read_text(encoding="utf-8").splitlines()
        snapshot = allocations.verify(raw, lines)
        for turn in ("cold", "retry"):
            verify_packing(raw[turn])
        case = current["cases"][name]
        timing = {k: raw["cold"][k] for k in ("ttft_s", "prefill_tps", "decode_tps")}
        timing["retry_ttft_s"] = raw["retry"]["ttft_s"]
        require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in timing.values()),
                "invalid timing")
        output[name] = dict(prompt_tokens=case["prompt_tokens"], cold=case["cold"], retry=case["retry"],
                            settings=case["settings"], prompt_kernels=case.get("prompt_kernels", "q8"), timing=timing,
                            allocation=snapshot)
    return dict(schema=1, scope="Single fixed-placement Qwen4 UD replay per length, Windows gfx1201",
                baseline=BASELINE.name, comparison=diff, cases=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fixtures", "results", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=("32k-parcel", "128k-parcel", "256k-parcel"),
                        default=["128k-parcel", "256k-parcel"])
    args = parser.parse_args()
    report = verify(args.fixtures, args.results, args.cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
