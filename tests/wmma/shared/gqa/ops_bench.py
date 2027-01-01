"""Synthetic single-split D128/D256 checks using the existing GQA paired harness."""
import argparse
from dataclasses import dataclass
import csv
import hashlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"pipeline"))
import gqa_bench as bench
from device import Device

PROJECT = HERE.parents[3]
ROOT = PROJECT/"benchmark-results/wmma-gfx1201-da5b3d9"
DEFAULT = PROJECT/"target/agent-packing/shared/v07/trial.hsaco"
SHAPES = {
    "d128": (128, 2, "op_attn_128", ["d128", "d128_k4"]),
    "d256": (256, 1, "op_attn_256", ["d256"]),
    "list256": (256, 1, "op_sparse_wave_256", ["list256", "list256_k2"]),
}
EXTRA = dict(d128=["d128_tile"], d256=["d256_tile", "d256_stash"],
             list256=["list256_pack", "list256_pack2"])


@dataclass(frozen=True)
class Case:
    policy: str
    start: int
    rows: int
    window: int = 0
    listed: int = 0
    cap: float = 0.
    probe: str = ""

    @property
    def name(self):
        return f"{self.probe or 'time'}-{self.policy}-{self.start}-{self.rows}-w{self.window}-k{self.listed}"

    @property
    def first(self):
        return self.start  # live KV count, excludes the first pending query

    @property
    def dense(self):
        return 0 if self.listed else self.rows

    @property
    def d(self):
        return SHAPES[self.policy][0]

    @property
    def kv(self):
        return SHAPES[self.policy][1]

    @property
    def waves(self):
        return 1 if self.listed else 4

    @property
    def grid(self):
        return self.kv, (self.rows+self.waves-1)//self.waves


def cases(kinds, rows):
    checks, timed = [], []
    for kind in kinds:
        if kind == "list256":
            checks += [Case(kind, 0, 129, listed=145, probe="mask"),
                       Case(kind, 2049, 131, listed=2051, probe="mask"),
                       Case(kind, 2048, 128, listed=256, probe="poison")]
            timed += [Case(kind, start, rows, listed=2048) for start in (8192, 65536)]
        else:
            checks += [Case(kind, 0, 129, probe="mask"),
                       Case(kind, 2053, 131, window=2048, probe="mask"),
                       Case(kind, 347, 129, window=129, cap=4., probe="cap"),
                       Case(kind, 15, 129, probe="poison")]
            timed += [Case(kind, 0, rows), Case(kind, 8192, rows, window=2048 if kind=="d128" else 0)]
    return tuple(checks), tuple(timed)


def inputs(case, seed):
    rng = np.random.default_rng(seed+case.start+case.d)
    q = rng.standard_normal((case.rows, case.kv*16, case.d), dtype="<f4")*.25
    if case.probe == "mask":
        q.fill(0)

    def cache(n, offset, ring=False):
        data = rng.integers(-127, 128, size=(n, 2, case.kv, case.d//32, 34), dtype="i1").view("u1")
        codes = data[..., 2:].view("i1")
        scales = data[..., :2].view("<f2")
        scales[:] = rng.uniform(0.0001, 0.017, size=scales.shape)
        if case.probe == "mask":
            ids = np.arange(n)
            if ring and case.start > n:
                ids += ((case.start-1-ids)//n)*n
            scales.fill(1/128)
            codes[:, 1] = ((offset+ids)%7+1)[:, None, None, None]
        return data

    live = cache(max(1, min(case.start, case.window or case.start)), 0, bool(case.window))
    pending = cache(case.rows, case.start)
    listed = np.full((case.rows, case.listed), 0xffffffff, dtype="<u4")
    if case.listed:
        for i in range(case.rows):
            visible = case.start+i+1
            n = min(case.listed, visible)
            listed[i, :n] = rng.choice(visible, n, replace=False)
        if case.probe == "mask":
            listed[:, 4::23] = 0xffffffff
    if case.probe == "poison":
        live[0, 1, 0, 0, :2].view("<f2")[0] = np.inf
        live[0, 1, 0, 0, 2:] = 0
        if case.listed:
            listed[:, 0] = 0
    return q, live, pending, listed


def oracle(case, y, ids):
    if case.probe == "poison":
        if not np.isnan(y[:, :16, 2:34]).all() or not np.isfinite(y[:, :, 34:]).all():
            raise ValueError("incorrect V error propagation")
        return
    if not np.isfinite(y).all() or not (y[..., 1]>0).all():
        raise ValueError("nonfinite or empty attention output")
    if case.probe == "mask":
        for i in range(case.rows):
            stop = case.start+i+1
            visible = (ids[i, ids[i] != 0xffffffff] if case.listed else
                       np.arange(max(0, stop-(case.window or stop)), stop))
            total = int((visible%7+1).sum())/128
            if not ((y[i, :, 0] == 0).all() and (y[i, :, 1] == len(visible)).all()
                    and (y[i, :, 2:] == total).all()):
                raise ValueError(f"causal ring/list mismatch at row {i}")


def fbits(x):
    return int(np.float32(x).view(np.uint32))


def launchers(gpu, records, external, case, arrays, dst):
    q, live, pending, ids = arrays
    tail = [case.first, case.listed or case.window, 1, case.rows, 16*case.kv,
            case.kv, fbits(1/np.sqrt(case.d))]
    args = ([q,live,pending,ids,dst,*tail] if case.listed
            else [q,live,pending,dst,*tail,fbits(case.cap)])
    jobs = {}
    image = gpu.module
    try:
        for label, row in records.items():
            gpu.module = external if label == "control" else image
            jobs[label] = gpu.kernel(row["kernel"], case.grid, 32*case.waves, *args)
    finally:
        gpu.module = image
    return jobs


def inspect(image, groups):
    notes = image.with_suffix(".notes").read_text()
    asm = image.with_suffix(".isa").read_text()
    meta, signatures = bench.metadata(notes), bench.signatures(notes)
    digest = bench.sha(image)
    rows, abi = {}, {}
    for name, kind in groups:
        ptrs = 5 if kind == "list256" else 4
        abi[name] = [bench.PTR]*ptrs + [bench.VAL]*(12-ptrs)
        if signatures.get(name) != abi[name] or meta[name]["wavefront_size"] != 32:
            raise ValueError(f"ABI mismatch {name}")
        m = meta[name]
        text = asm.split("<"+name+">:", 1)[1].split("\n\n", 1)[0]
        rows[name] = dict(kernel=name, module_sha256=digest, vgpr=m["vgpr_count"],
                          lds=m["group_segment_fixed_size"], private=m["private_segment_fixed_size"],
                          spill=m["vgpr_spill_count"]+m["sgpr_spill_count"],
                          scratch=text.count("scratch_load")+text.count("scratch_store"),
                          wmma=text.count("v_wmma_f32_16x16x16_f16"))
    return rows, abi


def selected(records, case):
    _, _, baseline, variants = SHAPES[case.policy]
    names = ["gqa_shared_"+v for v in variants+EXTRA[case.policy] if "gqa_shared_"+v in records]
    if not names:
        raise ValueError(f"no candidate for {case.policy}")
    return {"control": records[baseline], **{k:records[k] for k in names}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--module", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--kinds", nargs="+", choices=SHAPES, default=list(SHAPES))
    parser.add_argument("--variants", nargs="+", help="optional symbol suffixes from the selected shapes")
    parser.add_argument("--repeat", type=int, default=8)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--screen", action="store_true")
    action.add_argument("--checks-only", action="store_true")
    action.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args(argv)
    if not 128 <= args.rows <= 8192 or len(set(args.kinds)) != len(args.kinds):
        parser.error("choose 128..8192 rows and distinct shapes")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    probes, timed = cases(args.kinds, args.rows)
    original = args.module.with_name("gqa16.hsaco")
    with (PROJECT/"docs/results/gfx1201-pipeline/modules.csv").open() as f:
        [p3] = [r["sha256"] for r in csv.DictReader(f) if r["module"]=="gqa16"]
    if p3 != bench.sha(original) or p3 != bench.sha(args.root/"pipeline/p3/linked/gqa16.hsaco"):
        raise ValueError("P3 gqa16 image changed")
    controls, external_abi = inspect(original, [(SHAPES[k][2], k) for k in args.kinds])
    candidates = [(v, k) for k in args.kinds for v in SHAPES[k][3]+EXTRA[k]]
    selected_names = args.variants or [v for k in args.kinds for v in SHAPES[k][3]]
    if len(set(selected_names)) != len(selected_names) or set(selected_names)-set(dict(candidates)):
        parser.error("unknown or duplicated candidate")
    trial, trial_abi = inspect(args.module, [("gqa_shared_"+v, k) for v,k in candidates if v in selected_names])
    # The existing harness uses this key to open the external control object.
    # The actual name in each launch and each log is selected by its ABI.
    records = {**controls, **trial, "linked_fast": next(iter(trial.values()))}
    for k, v in {**controls, **trial}.items():
        print(k, v["vgpr"], v["private"], v["scratch"], flush=True)
    gpu = object.__new__(bench.RoutedDevice)
    gpu.abi, gpu.module = {**trial_abi, **external_abi}, bench.P(1)
    with patch.object(Device, "kernel", lambda g, *_: g.module.value):
        for case in (*probes, *timed):
            jobs = launchers(gpu, selected(records, case), bench.P(2), case,
                             [bench.P(3)]*4, bench.P(4))
            if any(m != (2 if k=="control" else 1) for k,m in jobs.items()):
                raise ValueError("wrong module in launcher")
    original_run = bench.run_case
    original_compare = bench.compare
    source = {}

    def compare(y, reference):
        result = original_compare(y, reference)
        if reference is not None:
            mismatch = y.view("<u4") != reference.view("<u4")
            result.update(ref_diff=int(mismatch[..., 0].sum()), mass_diff=int(mismatch[..., 1].sum()),
                          sum_diff=int(mismatch[..., 2:].sum()))
        return result

    def make_inputs(case, seed):
        arrays = inputs(case, seed)
        source[case.name] = {k+"_sha256": hashlib.sha256(v).hexdigest()
                             for k,v in zip(("q", "kv", "pending", "positions"), arrays)}
        return arrays

    def run(gpu, recs, external, case, seed, rounds, repeat, failed, pairs, record):
        def annotate(row):
            row.update(source[case.name], grid_x=case.grid[0], grid_y=case.grid[1],
                       threads=32*case.waves, width=case.d, kv_heads=case.kv, window=case.window,
                       listed=case.listed, cap=case.cap, scale_bits=fbits(1/np.sqrt(case.d)), splits=1)
            return row
        start = len(pairs)
        with (patch.dict(gpu.abi, external_abi), patch.object(bench, "HEADS", 16*case.kv),
              patch.object(bench, "WIDTH", case.d), patch.object(bench, "PARTIAL", case.d+2)):
            original_run(gpu, selected(recs, case), external, case, seed, rounds, repeat,
                         failed, pairs, lambda row: record(annotate(row)))
        for row in pairs[start:]:
            annotate(row)

    command = [str(args.root), "--module", str(args.module), "--out", str(args.out),
               "--control-module", str(original), "--repeat", str(args.repeat)]
    command += ["--screen"] if args.screen else ["--checks-only"] if args.checks_only else []
    if args.cpu_only:
        args.out.mkdir(parents=True, exist_ok=True)
        for case in (*probes,*timed):
            make_inputs(case, 120104)
        bench.write(args.out/"isa.csv", list({**controls, **trial}.values()))
        bench.save(args.out/"inputs.json", source)
        return
    try:
        with (patch.object(bench, "PROBES", probes), patch.object(bench, "windows", lambda *_: timed),
              patch.object(bench, "modules", lambda *_: records), patch.object(bench, "make_inputs", make_inputs),
              patch.object(bench, "launchers", launchers), patch.object(bench, "oracle", oracle),
              patch.object(bench, "compare", compare),
              patch.object(bench, "run_case", run)):
            bench.main(command)
    finally:
        path = args.out/"manifest.json"
        if path.exists():
            saved = bench.load(path)
            saved.update(scope="Synthetic single-split Q8 transformer partials against P3 gqa16",
                         wrapper_sha256=bench.sha(Path(__file__)), wrapper_argv=sys.argv, inputs=source)
            bench.save(path, saved)


if __name__ == "__main__":
    main()
