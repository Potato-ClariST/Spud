"""Use the original GQA L0 harness with the exact P3 control for each batch."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"pipeline"))
import gqa_bench as bench
import gqa_capture as capture


DOCS = HERE.parents[3]/"docs/results/gfx1201-pipeline"
ROOT = HERE.parents[3]/"benchmark-results/wmma-gfx1201-da5b3d9"
DEFAULT = HERE.parents[3]/"target/agent-packing/shared/v05/trial.hsaco"
PROBES = (*bench.PROBES, bench.Case(0, 129, "tail", "expedge"))


def read(name):
    with (DOCS/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@dataclass(frozen=True)
class Actual(capture.Capture):
    layer: int = 0

    @property
    def name(self):
        return f"{super().name}-l{self.layer}"


def selection(root):
    p = root/"pipeline/p3"
    chosen = bench.load(p/"selection.json")
    slots = {k: chosen[k] for k in ("sparse", "mixed")}
    if slots != dict(sparse="gqax_align_deep", mixed="gqax_dense_chain_q"):
        raise ValueError(f"not the P3 controls {slots}")
    [record] = [r for r in read("modules.csv") if r["module"] == "pipeline"]
    frozen = root/"pipeline/v06/trial.hsaco"
    for image in (frozen, p/"linked/pipeline.hsaco"):
        if bench.sha(image) != record["sha256"]:
            raise ValueError(f"P3 module changed {image}")
    meta = bench.inspect(frozen, list(slots.values()))
    return frozen, {slot: meta[name] for slot, name in slots.items()}


def candidate(image, requested):
    if not requested:
        requested = [n for n in bench.signatures(image.with_suffix(".notes").read_text())
                     if n.startswith("gqax_shared_")]
        if not requested:
            raise ValueError("no shared attention kernels")
    records = bench.inspect(image, requested)
    records["linked_fast"] = records.pop(bench.FAST)
    return records


def sources(args):
    cases = []
    if args.mode in ("both", "mixed"):
        cases += [bench.Case(0, t) for t in args.rows]
    if args.mode in ("both", "real"):
        cases += [Actual(start, 8192, "captured", "", layer)
                  for start in args.starts for layer in args.layers]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("missing or duplicated case")
    return cases


def controls_for(records, case):
    # The underlying launcher selects the external module by the control
    # label. All other kernels use the same candidate object. Stock fast is
    # a check-only anchor on the synthetic boundary probes.
    name = "mixed" if case.dense else "sparse"
    selected = {"control": records[name]}
    selected.update((k, v) for k, v in records.items()
                    if k not in ("sparse", "mixed") and (case.probe or k != "linked_fast"))
    return selected


def check_launchers(image, extra, records, cases):
    """Exercise RoutedDevice argument checks and module selection without HIP."""
    gpu = object.__new__(bench.RoutedDevice)
    gpu.module = bench.P(1)
    external = bench.P(2)
    gpu.abi = bench.signatures(image.with_suffix(".notes").read_text())
    def hook(device, name, grid, threads, *args):
        return (device.module.value, name, grid, threads, args)
    from device import Device
    with patch.dict(gpu.abi, extra), patch.object(Device, "kernel", hook):
        for case in cases:
            chosen = controls_for(records, case)
            jobs = bench.launchers(gpu, chosen, external, case,
                                   [bench.P(3), bench.P(4), bench.P(5)], bench.P(6))
            for label, (module, name, grid, threads, values) in jobs.items():
                if (module != (2 if label == "control" else 1) or name != chosen[label]["kernel"]
                        or grid != (2, case.rows) or threads != 32 or values[3:5] != (case.first, case.dense)):
                    raise ValueError(f"wrong module or launch {label} {case.name}")


def captured(root, case, expected):
    stem = f"s{case.start}-n{case.rows}-l{case.layer}"
    data = root/"pipeline/sample/tensors"
    files = [data/f"{stem}-{suffix}.bin" for suffix in ("positions", "query", "kv")]
    arrays, info = capture.read_inputs(case, *files)
    for name in ("positions_sha256", "q_sha256", "kv_sha256"):
        if info[name] != expected[name]:
            raise ValueError(f"capture mismatch {case.name} {name}")
    return arrays, info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--module", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("both", "real", "mixed"), default="both")
    parser.add_argument("--starts", type=int, nargs="+", choices=(8192, 65536), default=[8192, 65536])
    parser.add_argument("--layers", type=int, nargs="+", choices=(3, 19, 39), default=[3, 19, 39])
    parser.add_argument("--rows", type=int, nargs="+", default=[2060, 8192])
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--repeat", type=int, default=2)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--checks-only", action="store_true")
    action.add_argument("--screen", action="store_true")
    action.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    cases = sources(args)
    p3, baseline = selection(args.root)
    records = {**baseline, **candidate(args.module, args.variants)}
    # RoutedDevice initially knows only the candidate image's signatures.
    # Import just the two validated external symbols from the P3 notes.
    signatures = bench.signatures(p3.with_suffix(".notes").read_text())
    extra = {r["kernel"]: signatures[r["kernel"]] for r in baseline.values()}
    check_launchers(args.module, extra, records, (*PROBES, *cases))
    print("P3", {k: v["kernel"] for k, v in baseline.items()}, flush=True)
    for k, row in records.items():
        print(k, {m: row[m] for m in ("vgpr", "lds", "spill", "scratch")}, flush=True)
    known = {(int(r["start"]), int(r["layer"])): r for r in read("gqa-captures.csv")}
    outputs = {r["run"]: r["output_sha256"] for r in read("l0-gqa.csv")
               if r["variant"] == baseline["sparse"]["kernel"] and r["page_policy"] == "captured"}
    checked = {}
    original_make = bench.make_inputs
    original_run = bench.run_case

    def inputs(case, seed):
        if case.probe == "expedge":
            # Unit Q after conversion. Force both sides of the denormal
            # guard and of the lazy peak update in sequential full tiles.
            q, kv, ids = original_make(case, seed)
            q.fill(0)
            q[..., 0] = 16*np.log(2)
            kv[:, :2] = 0
            scale = kv[..., :2].view("<f2")[..., 0]
            codes = kv[..., 2:].view("i1")
            levels = np.array([0, -125.9375, -126, -1, -2, -6, -12, -15], dtype="<f2")
            values = np.resize(levels, len(kv))
            values[[17,18,19,32,48]] = [-126.0625, -145, -151, 14, 14.015625]
            scale[:, :2, 0] = np.abs(values[:, None])
            codes[:, :2, 0, 0] = np.sign(values[:, None])
            return q, kv, ids
        if not isinstance(case, Actual):
            return original_make(case, seed)
        expected = known[(case.start, case.layer)]
        arrays, info = captured(args.root, case, expected)
        checked[case.name] = dict(info, layer=case.layer, output_sha256=outputs[expected["run"]])
        return arrays

    def run(gpu, rows, external, case, seed, rounds, repeat, failed, pairs, record):
        def pin(row):
            record(row)
            if (isinstance(case, Actual) and row["phase"] == "check" and row["variant"] == "control"
                    and row.get("output_sha256") != checked[case.name]["output_sha256"]):
                raise ValueError(f"archived P3 output mismatch {case.name}")
        with patch.dict(gpu.abi, extra):
            return original_run(gpu, controls_for(rows, case), external, case, seed,
                                rounds, repeat, failed, pairs, pin)

    command = [str(args.root), "--out", str(args.out), "--module", str(args.module),
               "--control-module", str(p3), "--repeat", str(args.repeat)]
    command += ["--screen"] if args.screen else ["--checks-only"] if args.checks_only else []
    details = dict(wrapper_sha256=bench.sha(Path(__file__)), capture_sha256=bench.sha(Path(capture.__file__)),
                   argv=sys.argv if argv is None else list(map(str, argv)), cpu_only=args.cpu_only,
                   controls={c.name: controls_for(records, c)["control"]["kernel"]
                             for c in (*PROBES, *cases)}, complete=False, captures=checked)
    try:
        if args.cpu_only:
            args.out.mkdir(parents=True, exist_ok=True)
            bench.write(args.out/"isa.csv", [dict(variant=k, **v) for k, v in records.items()])
            for case in cases:
                if isinstance(case, Actual):
                    inputs(case, 0)
        else:
            # Keep original guards, warm-up, paired timing, sampling order,
            # synthetic probes, comparisons and telemetry in one place.
            with (patch.object(bench, "PROBES", PROBES),
                  patch.object(bench, "modules", lambda *_: records),
                  patch.object(bench, "windows", lambda *_: cases),
                  patch.object(bench, "make_inputs", inputs),
                  patch.object(bench, "run_case", run)):
                bench.main(command)
        details["complete"] = True
    finally:
        if args.out.exists():
            bench.save(args.out/"p3-replay.json", details)
            if checked:
                bench.write(args.out/"captures.csv",
                            [dict(case=k, **v) for k, v in checked.items()])
            manifest = args.out/"manifest.json"
            if manifest.exists():
                saved = bench.load(manifest)
                saved.update(scope="P3 GQA partials, captured Q/Q8 KV or synthetic mixed and edge cases",
                             p3_replay=details)
                bench.save(manifest, saved)


if __name__ == "__main__":
    main()
