"""L0 probes for the listed Q8 path. Reuse P3, S3 and the original guard harness."""

import argparse
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import stage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gqa"))
import ops_bench as ops

# One nonzero signed byte in one V block. All K and Q are zero, so every
# visible position has probability numerator 1 and the partial is an exact sum.
# V[0] remains the operand for the missing (-1) entry, with probability 0.
# A live/pending value is (cache, list index, channel, scale, code).
SAMPLES = {
    "safe_limit": ("live", 0, 7, 511.75, -128),
    "safe_512": ("live", 2047, 31, 512, 127),
    "overflow_127": ("live", 0, 0, 1024, 127),
    "overflow_neg128": ("live", 15, 47, 512, -128),
    "overflow_pending": ("pending", 2034, 248, -1024, 127),
    "overflow_masked": ("sentinel", 0, 80, 1024, 127),
}
ORIGINAL_CASES, ORIGINAL_INPUTS, ORIGINAL_ORACLE = ops.cases, ops.inputs, ops.oracle
ORIGINAL_COMPARE = ops.bench.compare
SYMBOL = "gqa_shared_list256_pack"


def cases(kinds, rows):
    probes, timed = ORIGINAL_CASES(kinds, rows)
    extra = tuple(ops.Case("list256", 2048, 128, listed=2048, probe=p) for p in SAMPLES)
    return probes + extra, timed


def inputs(case, seed):
    if case.probe not in SAMPLES:
        return ORIGINAL_INPUTS(case, seed)
    which, pos, channel, scale, code = SAMPLES[case.probe]
    q = np.zeros((case.rows, 16, case.d), dtype="<f4")
    live = np.zeros((case.start, 2, 1, case.d // 32, 34), dtype="u1")
    pending = np.zeros_like(live[:case.rows])
    ids = np.tile(np.arange(case.listed, dtype="<u4"), (case.rows, 1))
    if which == "sentinel":
        ids[:, pos] = 0xffffffff
    if which == "pending":
        ids[:, pos] = case.start
        storage, slot = pending, 0
    else:
        storage, slot = live, pos
    block = storage[slot, 1, 0, channel // 32]
    block[:2].view("<f2")[0] = scale
    block[2:].view("i1")[channel % 32] = code
    return q, live, pending, ids


def oracle(case, y, ids):
    if case.probe not in SAMPLES:
        return ORIGINAL_ORACLE(case, y, ids)
    which, _, channel, scale, code = SAMPLES[case.probe]
    if not np.all(y[..., 0] == 0) or not np.all(y[..., 1] == case.listed - int(which == "sentinel")):
        raise ValueError("unexpected control peak or mass")
    with np.errstate(over="ignore", invalid="ignore"):
        target = np.float32(np.float16(scale * code)) * np.float32(which != "sentinel")
    values = np.zeros(case.d, dtype="<f4")
    values[channel] = target
    correct = (y[..., 2:] == values) | (np.isnan(y[..., 2:]) & np.isnan(values))
    if not correct.all():
        raise ValueError("unexpected control V sum or nonfinite location")


def compare(y, ref):
    row = ORIGINAL_COMPARE(y, ref)
    row.update(nan=int(np.isnan(y).sum()), posinf=int(np.isposinf(y).sum()),
               neginf=int(np.isneginf(y).sum()))
    if ref is not None:
        finite = np.isfinite(y) & np.isfinite(ref)
        same = finite | (np.isposinf(y) & np.isposinf(ref)) | (np.isneginf(y) & np.isneginf(ref))
        same |= np.isnan(y) & np.isnan(ref)
        row.update(class_diff=int((~same).sum()),
                   finite_diff=int((finite & (y.view("<u4") != ref.view("<u4"))).sum()))
    return row


def run(root, module, out, baseline, timed):
    command = ["--root", str(root), "--module", str(module), "--out", str(out),
               "--kinds", "list256", "--variants", "list256_pack", "--repeat", "8"]
    if baseline or not timed:
        command.append("--checks-only")
    with (patch.object(ops, "cases", cases), patch.object(ops, "inputs", inputs),
          patch.object(ops, "oracle", oracle), patch.object(ops.bench, "compare", compare)):
        try:
            ops.main(command)
        except ValueError as exc:
            # S3 is a negative control. Retain its failed manifest and only
            # continue on the exact mismatch signal from this one kernel.
            if not baseline or str(exc) != f"bitwise or sentinel mismatches ['{SYMBOL}']":
                raise
    path = out / "manifest.json"
    manifest = ops.bench.load(path)
    manifest.update(guard_sha256=ops.bench.sha(Path(__file__)), stage_sha256=ops.bench.sha(Path(stage.__file__)),
                    arm="S3" if baseline else "guarded", samples=SAMPLES)
    ops.bench.save(path, manifest)
    with (out / "checks.csv").open(encoding="utf8") as source:
        checks = list(csv.DictReader(source))
    probes, timed_cases = cases(["list256"], 512)
    expected = {(c.name, arm) for c in (*probes, *timed_cases) for arm in ("control", SYMBOL)}
    if len(checks) != len(expected) or {(r["case"], r["variant"]) for r in checks} != expected:
        raise ValueError("missing or repeated check")
    for row in checks:
        if row["guards"] != "True" or int(row["unwritten"]) or int(row["padding_changed"]):
            raise ValueError("memory guard or output coverage failure")
        if row["ok"] != "True":
            if (not baseline or row["variant"] != SYMBOL or not row["probe"].startswith("overflow_")
                    or int(row["mass_diff"]) or int(row["ref_diff"]) or int(row["finite_diff"])
                    or not int(row["class_diff"])):
                raise ValueError("unexpected mismatch " + str(row))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ops.ROOT)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--time", action="store_true", help="six pairs against P3 after guarded checks")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    expected = ops.bench.load(args.root / "shared/s3/images.json")["attention"]["sha256"]
    if ops.bench.sha(ops.DEFAULT) != expected or ops.bench.sha(args.module) == expected:
        raise ValueError("S3 image or independent trial identity mismatch")
    previous = run(args.root, ops.DEFAULT, args.out / "s3", True, False)
    current = run(args.root, args.module, args.out / "guarded", False, args.time)
    reference = {}
    keys = ("q_sha256", "kv_sha256", "pending_sha256", "positions_sha256", "output_sha256", "module_sha256")
    for arm, checks in (("s3", previous), ("guarded", current)):
        for row in checks:
            if row["variant"] == "control":
                signature = tuple(row[k] for k in keys)
                if reference.setdefault(row["case"], signature) != signature:
                    raise ValueError("P3 reference changed")
            row["arm"] = arm
    ops.bench.write(args.out / "checks.csv", previous + current)
    for name, checks in (("S3", previous), ("guarded", current)):
        print(name, "different classes", {r["probe"]: int(r["class_diff"]) for r in checks
                                           if r["variant"] == SYMBOL and r["ok"] != "True"})


if __name__ == "__main__":
    main()
