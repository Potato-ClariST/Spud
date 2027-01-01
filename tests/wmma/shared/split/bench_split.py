"""Measure split list attention, alone and with the original merge_splits kernel."""
import argparse
import csv
import ctypes as ct
import hashlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from cases import HERE, EMPTY, cases, inputs, ops, oracle

bench = ops.bench
CONTROL = "op_sparse_wave_256"
MERGE = "merge_splits"
CANDIDATES = ("k4v4", "k2v4", "k2v2", "scale")


def inspect_merge(path):
    notes = path.with_suffix(".notes").read_text()
    fields = bench.signatures(notes)[MERGE]
    if fields != [bench.PTR]*3+[bench.VAL]*7:
        raise ValueError("merge_splits ABI")
    m = bench.metadata(notes)[MERGE]
    if m["wavefront_size"] != 32:
        raise ValueError("merge wavefront")
    return dict(kernel=MERGE, module_sha256=bench.sha(path), vgpr=m["vgpr_count"],
                lds=m["group_segment_fixed_size"], private=m["private_segment_fixed_size"],
                spill=m["vgpr_spill_count"]+m["sgpr_spill_count"]), fields


def inspect(root, module, names):
    with (ops.PROJECT/"docs/results/gfx1201-pipeline/modules.csv").open() as f:
        p3 = {x["module"]:x["sha256"] for x in csv.DictReader(f)}
    original = module.with_name("gqa16.hsaco")
    merge = module.with_name("kernels.hsaco")
    for path in (original, merge):
        if (bench.sha(path) != p3[path.stem] or
                bench.sha(root/"pipeline/p3/linked"/path.name) != p3[path.stem]):
            raise ValueError(f"unaligned control image {path}")
    control, abi = ops.inspect(original, [(CONTROL, "list256")])
    trials, trial_abi = ops.inspect(module, [(name, "list256") for name in names])
    merge_row, merge_abi = inspect_merge(merge)
    for name, row in {**control, **trials}.items():
        if not row["wmma"]:
            raise ValueError(f"missing FP16 WMMA in {name}")
        print(name, "vgpr", row["vgpr"], "spill", row["spill"], "scratch", row["scratch"], flush=True)
    # linked_fast is the trigger used by gqa_bench.main to load P3 gqa16.
    return (dict(linked_fast=control[CONTROL], **trials, merge=merge_row),
            {**abi, **trial_abi, MERGE:merge_abi})


class SplitDevice(bench.RoutedDevice):
    """The same unmodified P3 merge is launched on both arms."""

    def __init__(self, path):
        super().__init__(path)
        self.merge = bench.P()
        try:
            self.call("hipModuleLoad", ct.byref(self.merge), os.fsencode(path.with_name("kernels.hsaco")))
        except Exception:
            super().close()
            raise

    def close(self):
        try:
            if self.merge:
                self.call("hipModuleUnload", self.merge)
        finally:
            super().close()


def sequence(partial, merge):
    def launch():
        partial()
        merge()
    launch.blocks_per_cu = partial.blocks_per_cu
    launch.name = partial.name+"+"+merge.name
    return launch


def launchers(gpu, records, external, case, arrays, dst):
    cells = case.rows * case.heads
    temp = gpu.buf(cells * case.splits * (case.d+2) * 4) if case.merged else dst
    args = [*arrays, temp, case.first, case.listed, case.splits, case.rows, case.heads, case.kv,
            ops.fbits(1/np.sqrt(case.d))]
    jobs, trial = {}, gpu.module
    try:
        if case.merged:
            gpu.module = gpu.merge
            merge = gpu.kernel(MERGE, (cells, 1), case.d, temp, bench.P(), dst, case.splits,
                               case.d, case.d+2, 2, 0, 0, 0)
        for label, row in records.items():
            gpu.module = external if label == "control" else trial
            partial = gpu.kernel(row["kernel"], case.grid, 32, *args)
            jobs[label] = sequence(partial, merge) if case.merged else partial
    finally:
        gpu.module = trial
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ops.ROOT)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=16)
    parser.add_argument("--variants", nargs="+", choices=CANDIDATES, default=list(CANDIDATES))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--screen", action="store_true")
    group.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.variants)) != len(args.variants):
        parser.error("repeated variants")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)

    names = ["gqa_split_"+v for v in args.variants]
    records, abi = inspect(args.root, args.module, names)
    probes, timed = cases()
    source = {}
    run_case, compare = bench.run_case, bench.compare

    def make_inputs(case, seed):
        arrays = inputs(case, seed)
        ids = arrays[-1]
        info = {k+"_sha256":hashlib.sha256(a).hexdigest()
                for k, a in zip(("q","kv","pending","positions"),arrays,strict=True)}
        info.update(sentinel_count=int((ids == EMPTY).sum()),
                    later_ids=int(((ids != EMPTY) & (ids >= case.start+case.rows)).sum()))
        source[case.name] = info
        return arrays

    def run(gpu, recs, external, case, seed, rounds, repeat, failed, pairs, record):
        def annotate(row):
            row.update(source[case.name], stage=case.stage, row_offset=case.offset, listed=case.listed,
                       heads=case.heads, kv_heads=case.kv, grid_x=case.grid[0], grid_y=case.grid[1],
                       splits=case.splits, verify=case.verify, stride=case.d+2, width=case.d,
                       scale_bits=ops.fbits(1/np.sqrt(case.d)), guard_bytes_each_side=256,
                       merge_sha256=records["merge"]["module_sha256"] if case.merged else None)
            return row

        def compare_split(y, ref):
            result = compare(y, ref)
            if ref is not None:
                diff = y.view("<u4") != ref.view("<u4")
                for kind, fn in (("nan", np.isnan), ("inf", np.isinf)):
                    result[kind+"_diff"] = int((fn(y) != fn(ref)).sum())
                if not case.merged:
                    result.update(peak_diff=int(diff[..., 0].sum()), mass_diff=int(diff[..., 1].sum()),
                                  sum_diff=int(diff[..., 2:].sum()))
            return result

        count = case.heads if case.merged else case.heads*case.splits
        stride = case.d if case.merged else case.d+2
        arms = dict(control=recs["linked_fast"], **{k:recs[k] for k in names})
        start = len(pairs)
        with (patch.dict(gpu.abi, abi), patch.object(bench, "HEADS", count),
              patch.object(bench, "WIDTH", case.d), patch.object(bench, "PARTIAL", stride),
              patch.object(bench, "compare", compare_split)):
            run_case(gpu, arms, external, case, seed, rounds, repeat, failed, pairs,
                     lambda row: record(annotate(row)))
        for row in pairs[start:]:
            annotate(row)

    command = [str(args.root), "--module", str(args.module), "--out", str(args.out), "--control-module",
               str(args.module.with_name("gqa16.hsaco")), "--repeat", str(args.repeat)]
    command += ["--screen"] if args.screen else ["--checks-only"] if args.checks_only else []
    try:
        with (patch.object(bench, "PROBES", probes), patch.object(bench, "windows", lambda *_: timed),
              patch.object(bench, "modules", lambda *_: records), patch.object(bench, "RoutedDevice", SplitDevice),
              patch.object(bench, "make_inputs", make_inputs), patch.object(bench, "launchers", launchers),
              patch.object(bench, "oracle", oracle), patch.object(bench, "run_case", run)):
            bench.main(command)
    finally:
        manifest = args.out/"manifest.json"
        if manifest.exists():
            saved = bench.load(manifest)
            saved.update(scope="Synthetic Q8 split lists. P3 attention vs guarded WMMA, same P3 merge.",
                         wrapper_argv=sys.argv, inputs=source, source_sha256={
                             path.name:bench.sha(path) for path in (Path(__file__), HERE/"cases.py",
                                 Path(ops.__file__), HERE.parent/"guarded/stage.py")})
            bench.save(manifest, saved)


if __name__ == "__main__":
    main()
