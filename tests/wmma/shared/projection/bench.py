"""Replay GGUF dense projections with the existing pipeline pairing and bit checks.

Only the weight tensor and FP16 kernel choice change between projections.
--dry-run validates metadata, dispatch and ISA without initialising HIP.
--check-weights additionally checks raw GGUF storage on CPU.
"""
import argparse
import json
from pathlib import Path
import sys
import threading

import numpy as np

WMMA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WMMA))
from pipeline import q5_bench as replay
from reuse import half_route


# Actual tensors, not a performance policy. All kernels are format/shape only.
CASES = {
    "q5-in": ("v35-iq3s", "blk.{layer}.attn_qkv_gate.weight", "Q5_K", 2048, 12288),
    "q5-out": ("v35-iq3s", "blk.{layer}.ssm_out.weight", "Q5_K", 4096, 2048),
    "q8-in": ("v35-q4", "blk.{layer}.attn_qkv_gate.weight", "Q8_0", 2048, 12288),
    "q8-out": ("v35-q4", "blk.{layer}.ssm_out.weight", "Q8_0", 4096, 2048),
    "q8-shared-gate": ("v35-q4", "blk.{layer}.ffn_gate_shexp.weight", "Q8_0", 2048, 512),
    "q8-shared-up": ("v35-q4", "blk.{layer}.ffn_up_shexp.weight", "Q8_0", 2048, 512),
    "q8-shared-down": ("v35-q4", "blk.{layer}.ffn_down_shexp.weight", "Q8_0", 512, 2048),
    "nano-ffn-down": ("nano", "blk.0.ffn_down.weight", "Q8_0", 12288, 3072),
    "nano-up": ("nano", "blk.0.ffn_up.weight", "Q8_0", 3072, 12288),
    "nano-q": ("nano", "blk.3.attn_q.weight", "Q8_0", 3072, 4096),
    "nano-out": ("nano", "blk.3.attn_output.weight", "Q8_0", 4096, 3072),
    "nano-down": ("nano", "blk.3.ffn_latent_down.weight", "Q8_0", 3072, 768),
    "nano-latent": ("nano", "blk.3.ffn_latent_up.weight", "Q8_0", 768, 3072),
}
TILES = {"stream": (64, 512, 256), "short": (64, 256, 256),
         "local": (64, 512, 256), "ahead": (64, 512, 256),
         "edge": (64, 512, 256), "mini": (64, 128, 256)}


def plan(control, module, fmt, k, t, names):
    if fmt == "Q5_K":
        # Both full and masked P3 projection slots use q5x_lap.
        ref = replay.Arm(control, "q5x_lap")
        prefix = "sp_proj_q5_"
    elif fmt == "Q8_0":
        kernel, threads, tokens = half_route(3, k, t)
        ref = replay.Arm(control, kernel, (64, tokens, threads))
        prefix = "sp_proj_q8_"
    else:
        raise ValueError("unsupported projection encoding " + fmt)
    return {"fp": ref, **{name: replay.Arm(module, prefix + name, TILES[name]) for name in names}}


def storage(fmt, k, rows):
    return rows * (k//256*176 if fmt == "Q5_K" else k//32*34)


def matrix(asset, key, layer):
    model, name, fmt, k, rows = CASES[key]
    tensor = name.format(layer=layer)
    actual, dims, offset = asset["tensors"][tensor]
    if (actual != fmt or dims != [k, rows] or not 0 <= offset
            or asset["data_start"] + offset + storage(fmt, k, rows) > asset["size"]):
        raise ValueError("wrong GGUF matrix " + tensor)
    return dict(case=key, tensor=tensor, model=model, fmt=fmt, k=k, rows=rows)


def prepare(args):
    module, control = args.module.resolve(), (args.control or args.module).resolve()
    names = replay.vector(args.variants)
    if set(names) - TILES.keys():
        raise ValueError("unknown variant")
    tokens = replay.vector(args.tokens, int)
    if not all(1 <= t <= 8192 for t in tokens):
        raise ValueError("T must be between 1 and 8192")
    paths = {control, module}
    abis = {p: replay.signatures(p.with_suffix(".notes").read_text(encoding="utf8")) for p in paths}
    symbols = {p: {} for p in paths}
    symbols[control][replay.PACK] = 256
    assets, manifest, jobs, catalogs = {}, {}, [], {}
    for key in replay.vector(args.matrices):
        model = CASES[key][0]
        if model not in assets:
            index = args.root / ("assets.json" if model == "nano" else "unsloth/assets.json")
            if index not in catalogs:
                catalogs[index] = replay.load(index)
            asset = assets[model] = catalogs[index][model]
            path = Path(asset["path"])
            if path.stat().st_size != asset["size"]:
                raise ValueError("GGUF length changed " + str(path))
            with path.open("rb") as src:
                header = replay.digest(src.read(asset["data_start"]))
            if header != asset["header_sha256"]:
                raise ValueError("GGUF header changed " + str(path))
            manifest[model] = dict(path=str(path), catalog_sha256=replay.sha(index), header_sha256=header,
                                   size=asset["size"], revision=asset.get("revision"),
                                   catalog_weight_sha256=asset.get("sha256"))
        meta = matrix(assets[model], key, args.layer)
        for t in tokens:
            modes = plan(control, module, meta["fmt"], meta["k"], t, names)
            for arm in modes.values():
                symbols[arm.module][arm.kernel] = arm.tile[2]
            jobs.append((dict(meta, t=t, prompt_length_eligible=t >= 128), modes))
    isa = {}
    for path in paths:
        isa.update(replay.read_isa(path, abis[path], symbols[path]))
    records = []
    for meta, modes in jobs:
        arms = {mode: dict(kernel=a.kernel, module=str(a.module), tile=a.tile,
                           grid=a.grid(meta["k"], meta["rows"], meta["t"])) for mode, a in modes.items()}
        records.append(dict(meta, arms=arms))
    info = dict(module=str(module), control=str(control), assets=manifest, cases=records,
                seed=args.seed, layer=args.layer, rounds=args.rounds, include_pack=args.include_pack,
                dry_run=args.dry_run, check_weights=args.check_weights, numpy=np.__version__,
                harness_sha256=replay.sha(Path(__file__)), replay_sha256=replay.sha(Path(replay.__file__)),
                route_sha256=replay.sha(WMMA/"reuse.py"),
                activation="independent PCG64, clipped normal, nonzero magnitude >= 1/1024",
                primary="paired median host_us, resident weight and prepacked FP16 input")
    return assets, jobs, abis, isa, info


def weight(asset, meta, reader):
    fmt, rows, k, raw, _ = replay.read(asset, meta["tensor"], reader)
    if ((fmt, k, rows) != (meta["fmt"], meta["k"], meta["rows"])
            or raw.shape != (rows, storage(fmt, k, 1))):
        raise ValueError("GGUF byte count mismatch " + meta["tensor"])
    return raw, replay.digest(raw)


def run(args):
    assets, jobs, abis, isa, info = prepare(args)
    out = args.out.resolve()
    out.mkdir(parents=True)
    replay.write(out/"isa.csv", list(isa.values()))
    reader = replay.reader(args.gguf_py) if args.check_weights or not args.dry_run else None
    if args.check_weights:
        info["verified_weights"] = {}
        for meta, _ in jobs:
            if meta["case"] not in info["verified_weights"]:
                info["verified_weights"][meta["case"]] = weight(assets[meta["model"]], meta, reader)[1]
    (out/"plan.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(len(jobs), "projection cases,", args.rounds, "rounds", flush=True)
    if args.dry_run:
        return

    control = Path(info["control"])
    telemetry = Path(replay.load(args.root/"v35.json")["telemetry"])
    gpu = replay.RoutedDevice(control)
    stop, handles, rows = threading.Event(), {}, []
    mon = threading.Thread(target=replay.monitor, args=(stop, telemetry, out), daemon=True)
    mon.start()
    try:
        with (out/"runs.jsonl").open("x", encoding="utf8") as log:
            call = replay.bind(gpu, control, abis, handles)
            loaded = None
            for meta, arms in jobs:
                try:
                    if loaded != meta["case"]:
                        raw, digest = weight(assets[meta["model"]], meta, reader)
                        loaded = meta["case"]
                        if args.check_weights and digest != info["verified_weights"][loaded]:
                            raise ValueError("tensor changed after preflight")
                    layer = int(meta["tensor"].split(".")[1])
                    x = replay.activation(args.seed, layer, meta["k"], meta["rows"], meta["t"])
                    spec = dict(meta, input_sha256=replay.digest(x), weight_sha256=digest)
                    result = replay.measure(gpu, call, control, arms, isa, log, spec,
                                            raw, x, args.rounds, args.include_pack)
                except Exception as exc:
                    replay.emit(log, **meta, phase="case_failed", error=str(exc))
                    raise
                rows.extend(result)
                print(loaded, meta["t"], [(r["kernel"], round(r["vs_fp"], 4))
                      for r in result if r["stage"] == "matrix"], flush=True)
    finally:
        stop.set()
        mon.join(5)
        try:
            replay.write(out/"summary.csv", rows)
            if (out/"runs.jsonl").is_file():
                replay.write(out/"raw.csv", list(replay.raw_table(out/"runs.jsonl")))
        finally:
            try:
                for path, handle in handles.items():
                    if path != control:
                        gpu.call("hipModuleUnload", handle)
            finally:
                gpu.close()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--control", type=Path, help="P3 q5x_lap and native p16_q8* module")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", default="128,473,513,1308,4096,8192")
    parser.add_argument("--matrices", default="q5-in,q5-out,q8-in,q8-out", help=", ".join(CASES))
    parser.add_argument("--variants", default="stream,short", help=", ".join(TILES))
    parser.add_argument("--layer", type=int, default=10)
    parser.add_argument("--seed", type=int, default=107291)
    parser.add_argument("--gguf-py", type=Path, default=Path("F:/AI/llama.cpp/gguf-py"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-weights", action="store_true")
    parser.add_argument("--include-pack", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rounds", type=int, default=6)
    group.add_argument("--screen", action="store_const", dest="rounds", const=1)
    args = parser.parse_args(argv)
    if args.rounds < 1 or (args.rounds > 1 and args.rounds % 2):
        parser.error("use --screen or a positive even number of paired rounds")
    if args.layer < 0 or args.seed < 0 or set(replay.vector(args.matrices)) - CASES.keys():
        parser.error("invalid seed, layer or matrices")
    return args


if __name__ == "__main__":
    run(arguments())
