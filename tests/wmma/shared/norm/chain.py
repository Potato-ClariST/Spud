"""Time and check normalization together with its three P3 consumers."""
import json
import os
from pathlib import Path
import sys

import numpy as np

PIPE = Path(__file__).resolve().parents[2]/"pipeline"
sys.path[:0] = [str(PIPE), str(PIPE/"hcdown")]
import bench_hcdown as down
from device import N
from q4 import sensors
from q5_bench import Arm, bind, check_output, digest
from routed import RoutedDevice, signatures

DOWN, UP = "hcxd_next", "hcx_cols"


class ChainDevice(RoutedDevice):
    def elapsed(self, jobs, count=1):
        chain = getattr(jobs[0], "chain", False)
        if chain:
            for addr, shape in self.outputs:
                self.call("hipMemset", addr, 255, N(shape[0]*shape[1]*4))
        timing = super().elapsed(jobs, count)
        if chain:
            # The outputs are deterministic across all slots. Check the
            # last one after each timed block and after every warm-up.
            got = [self.download(addr, shape, np.uint32) for addr, shape in self.outputs]
            for i, data in enumerate(got):
                check_output(data, None if self.ref is None else self.ref[i])
            if self.ref is None:
                self.ref = got
        return timing


class ChainTrace:
    """The pilot uses 'inject' to prepare storage. Label complete timings separately."""
    def __init__(self, trace):
        self.trace = trace

    def write(self, text):
        if text.strip():
            record = json.loads(text)
            record.update(stage="chain", launches_per_sample=4)
            text = json.dumps(record, allow_nan=False)
        return self.trace.write(text)

    def flush(self):
        self.trace.flush()


def case(trial, gpu, launch, args, trace, paths, tensors, n, names):
    ctrl, module, head, proj = paths
    gd, gu = gpu.upload(tensors["down"]), gpu.upload(tensors["up"])
    code = gpu.buf(n*260*4)
    y = gpu.buf(n*2048*4)
    gpu.outputs = ((code, (n, 260)), (y, (n, 2048)))
    gpu.ref = None
    grid, block, scratch = down.geometry(DOWN, n)
    if block != (256, 1) or scratch:
        raise ValueError("recheck downstream geometry")

    def kernel(name, size, *params):
        unit = module if name in names else ctrl
        job = launch(Arm(unit, name), trial.grid(name, size), *params)
        if name == trial.CODE:  # prepare the preceding sublayer's write gates
            return job
        x, _, _, gain, scales, packed, *_ = params
        project = launch(Arm(proj, DOWN), grid, gd, packed, code, 8192, 260, n, n+64, trial.P())
        repack = launch(Arm(ctrl, trial.CODE), (n, 1), code, 1, packed, n+64)
        mix = launch(Arm(head, UP), (128, (n+127)//128), gu, packed, x, gain, scales, y, n)

        def sequence():
            job()
            project()
            repack()
            mix()

        sequence.chain = True
        sequence.blocks_per_cu = job.blocks_per_cu
        return sequence

    rows = trial.run_case(gpu, kernel, args, "inject", n, names, tensors, ChainTrace(trace))
    for row in rows:
        row.update(stage="chain", code_sha256=digest(gpu.ref[0]), hc_out_sha256=digest(gpu.ref[1]))
    return rows


def run(trial, args):
    module = args.module.resolve()
    base = args.root/"pipeline/p3"
    selection = trial.load(base/"selection.json")
    if (selection["hcdown"], selection["hc"]) != (DOWN, UP):
        raise ValueError("P3 downstream selection changed")
    # Older candidates predate -Chain. Use a separately built set of P3
    # sidecars without replacing any candidate binary or prior artifacts.
    consumers = Path(os.getenv("SPUD_L0_NORM_CONSUMERS", module.parent)).resolve()
    paths = [args.control.resolve(), module, consumers/"pipeline.hsaco", consumers/"hcdown.hsaco"]
    for path in paths[2:]:
        if trial.sha(path) != trial.sha(base/"linked"/path.name):
            raise ValueError("rebuild with -Chain")
    tokens = trial.sequence(args.tokens, int)
    names = trial.sequence(args.variants or "normx_tile_io,normx_queue_io,normx_bias")
    if (set(names)-set(trial.NORMS) or not all(128 <= n <= 895 for n in tokens)
            or not 1 <= args.repeat <= 8 or args.rounds < 1 or (args.rounds > 1 and args.rounds % 2)):
        raise ValueError("invalid P3 chain configuration")
    trial.GATES = (UP,)
    abis, records = {}, []
    for path, symbols in zip(paths[:3], [[trial.NORM, trial.CODE], names, [UP]], strict=True):
        abis[path], info = trial.inspect(path, symbols)
        records.extend(info)
    abis[paths[3]] = signatures(paths[3].with_suffix(".notes").read_text())
    records.append(down.inspect(paths[3], [DOWN])[DOWN])
    asset = trial.load(args.root/"unsloth/assets.json")["v35-iq3s"]
    tensors = trial.weights(asset, "blk.0.hc_attn")
    tensors["down"], _ = down.weights(asset, "blk.0.hc_attn")
    out = args.out.resolve()
    out.mkdir(parents=True)
    trial.write(out/"isa.csv", records)
    trial.save(out/"plan.json", dict(command=sys.argv, tokens=tokens, names=names, seed=args.seed,
               rounds=args.rounds, repeat=args.repeat, dry_run=args.dry_run, driver_sha256=trial.sha(__file__),
               harness_sha256=trial.sha(trial.__file__), tensors={k: digest(v) for k, v in tensors.items()},
               consumers=str(consumers), sequence=["norm_pack_prompt or candidate", DOWN, trial.CODE, UP],
               primary="host_us per complete four-launch chain, not per kernel",
               state="independent input write gates, shared P3 D4 workspace repacked in place"))
    if args.dry_run:
        return
    gpu = ChainDevice(paths[0])
    handles, results = {}, []
    try:
        launch = bind(gpu, paths[0], abis, handles)
        with sensors(trial.load(args.root/"v35.json"), out), (out/"runs.jsonl").open("x") as trace:
            for n in tokens:
                rows = case(trial, gpu, launch, args, trace, paths, tensors, n, names)
                results.extend(rows)
                print(n, [(r["kernel"], round(r.get("vs_control", 0), 3)) for r in rows], flush=True)
        if any(r["status"] != "recorded" for r in results):
            raise ValueError("failed candidate, see runs.jsonl")
    finally:
        try:
            trial.write(out/"summary.csv", results)
            if (out/"runs.jsonl").is_file():
                trial.write(out/"raw.csv", list(trial.table(out/"runs.jsonl")))
        finally:
            for path, handle in handles.items():
                if path != paths[0]:
                    gpu.call("hipModuleUnload", handle)
            gpu.close()
