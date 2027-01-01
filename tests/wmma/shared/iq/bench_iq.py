"""L0 IQ3 dense projections on real Muse/Nano GGUFs and independent activations.

Reuse the existing Q5 harness for launch, packing, paired timing, output bits,
red zones and summaries. Both baseline code objects must occur in P3 verbatim.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
import q5_bench as bench

FORMATS = {10: ("IQ3_XXS", 98), 12: ("IQ3_S", 110)}
TILES = {
    "raw": (64, 512, 256), "lut": (64, 512, 256), "half": (64, 512, 256),
    "wide": (64, 1024, 512), "slim": (32, 1024, 256), "small": (32, 512, 256),
    "half_full": (64, 512, 256),
    "stream": (64, 512, 256), "stream_raw": (64, 512, 256),
    "flow": (64, 512, 256), "flow_raw": (64, 512, 256),
    "local": (64, 512, 256), "ahead": (64, 512, 256),
    "short": (64, 256, 256), "thin": (32, 512, 256), "bulk": (64, 1024, 512),
}
SHAPES = {
    "muse_gate": ("muse", 10, "ffn_gate", 6656, 19968),
    "muse_up": ("muse", 10, "ffn_up", 6656, 19968),
    "muse_down": ("muse", 10, "ffn_down", 19968, 6656),
    "muse_attn": ("muse", 10, "attn_gate", 6656, 4096),
    "muse_out": ("muse", 12, "attn_output", 4096, 6656),
}
for code in (10, 12):
    for label, role, k, rows in (("gate", "attn_gate", 3072, 1536), ("k", "attn_k", 3072, 9216),
                                ("q", "attn_q", 3072, 3072), ("v", "attn_v", 3072, 4608),
                                ("out", "attn_output", 1536, 3072), ("up", "ffn_up_shexp", 3072, 4096)):
        SHAPES[f"nano_{label}{code}"] = ("nano", code, role, k, rows)
SHAPES["nano_down12"] = ("nano", 12, "ffn_down_shexp", 4096, 3072)
SCREEN = "muse_gate,muse_down,muse_attn,muse_out,nano_k10,nano_k12"


def checked_images(root, folder):
    p3 = root / "pipeline/p3"
    exe = p3 / "spud-pipeline.exe"
    image = exe.read_bytes()
    exe_hash = bench.digest(image)
    with (p3 / "embedded.csv").open(encoding="utf-8-sig", newline="") as src:
        manifest = {r["module"]: r for r in csv.DictReader(src)}
    linked = root / "direct/linked"
    # The P3 folder has HSACO but no disassembly. Consume the matching
    # archived notes and ISA only after proving byte-for-byte identity.
    for unit in ("kernels", "quants"):
        obj = (p3 / "linked" / (unit+".hsaco")).read_bytes()
        row = manifest[unit]
        if (row["exe_sha256"] != exe_hash or row["sha256"] != bench.digest(obj)
                or image.count(obj) != 1 or obj != (linked / (unit+".hsaco")).read_bytes()):
            raise ValueError("modified P3 control " + unit)
    for path in (linked / "modules.csv", folder / "modules.csv"):
        with path.open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                name = Path(row["Path"]).name
                if path.parent == linked and not name.startswith(("kernels.", "quants.")):
                    continue
                actual = path.parent / name if (path.parent / name).is_file() else Path(row["Path"])
                if bench.sha(actual) != row["Hash"].lower():
                    raise ValueError("changed input: " + name)
    return exe_hash, linked / "kernels.hsaco", linked / "quants.hsaco", folder / "iq.hsaco"


def choose(asset, code, role, k, rows, index):
    fmt, span = FORMATS[code]
    options = []
    for key, (kind, shape, offset) in asset["tensors"].items():
        if not key.startswith("blk.") or not key.endswith("."+role+".weight") or kind != fmt:
            continue
        if (shape[:2] != [k, rows] or any(n != 1 for n in shape[2:]) or offset < 0 or
                asset["data_start"]+offset+rows*k//256*span > asset["size"]):
            raise ValueError(f"incorrect GGUF matrix {key}: {shape}")
        options.append((int(key.split(".")[1]), key))
    if index < 0 or index >= len(options):
        raise ValueError(f"no matching {role}/{fmt} at index {index}")
    return sorted(options)[index]


def symbol(name, code):
    return f"iqd_{name.removesuffix('_full')}_{code}" + ("_full" if name.endswith("_full") else "")


def prepare(args):
    root, folder = args.root.resolve(), args.module.resolve()
    exe, control, quant, module = checked_images(root, folder)
    catalog = root / "assets.json"
    assets = bench.load(catalog)
    selected = list(SHAPES) if args.cases == "all" else bench.vector(args.cases)
    variants = list(TILES) if args.variants == "all" else bench.vector(args.variants)
    tokens = bench.vector(args.tokens, int)
    if not (set(selected) <= set(SHAPES) and set(variants) <= set(TILES) and
            min(tokens) >= 1 and max(tokens) <= 8192):
        raise ValueError("review case, variant or input lengths")
    list(bench.orders(("fp", *variants), args.rounds))
    abis = {p: bench.signatures(p.with_suffix(".notes").read_text()) for p in (control, quant, module)}
    if args.variants == "all":
        variants = [name for name in variants if symbol(name, 10) in abis[module]]
    requested = {control: {bench.PACK: 256}, quant: {}, module: {}}
    cases, headers = [], {}
    for label in selected:
        model, code, role, k, rows = SHAPES[label]
        asset = assets[model]
        if model not in headers:
            path = Path(asset["path"])
            st = path.stat()
            if (st.st_size, st.st_mtime_ns) != (asset["size"], asset["modified_ns"]):
                raise ValueError("GGUF changed: " + path.name)
            with path.open("rb") as f:
                headers[model] = bench.digest(f.read(asset["data_start"]))
            if headers[model] != asset["header_sha256"]:
                raise ValueError("incorrect GGUF header")
        layer, tensor = choose(asset, code, role, k, rows, args.index)
        base = f"p16_any_{code}"
        requested[quant][base] = 256
        for t in tokens:
            arms = {"fp": bench.Arm(quant, base)}
            for name in variants:
                arm = bench.Arm(module, symbol(name, code), TILES[name])
                if arm.grid(k, rows, t):
                    requested[module][arm.kernel] = arm.tile[2]
                    arms[name] = arm
            if len(arms) == 1:
                raise ValueError("no eligible candidate for this T")
            cases.append((dict(case=label, tensor=tensor, model=model, fmt=FORMATS[code][0],
                               layer=layer, t=t, k=k, rows=rows, code=code), arms))
    isa = {}
    for path, names in requested.items():
        isa.update(bench.read_isa(path, abis[path], names))
    for (path, name), row in isa.items():
        if path == module and (row["spill"] or row["private"] or row["scratch"]):
            raise ValueError("review candidate scratch before timing: " + name)
    plan = dict(command=sys.argv, p3_exe_sha256=exe, driver_sha256=bench.sha(__file__),
                harness_sha256=bench.sha(bench.__file__), gguf_header_sha256=headers,
                catalog_sha256=bench.sha(catalog), modules={str(p): bench.sha(p) for p in abis},
                seed=args.seed, source="independent PCG64 clips and production FP16 activation pack",
                rounds=args.rounds, include_pack=args.include_pack, dry_run=args.dry_run,
                primary="paired sync host_us, resident weights, prepacked FP16, matrix only",
                cases=[dict(info, launches={name: (a.kernel, a.grid(info["k"], info["rows"], info["t"]), a.tile[2])
                                            for name, a in arms.items()}) for info, arms in cases])
    return assets, control, abis, isa, cases, plan


def run(args):
    start = time.time()
    assets, control, abis, isa, cases, plan = prepare(args)
    out = args.out.resolve()
    out.mkdir(parents=True)
    bench.write(out/"isa.csv", list(isa.values()))
    (out/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    gguf = bench.reader(args.gguf_py)
    gpu, handles, stop, mon = None, {}, threading.Event(), None
    rows, inputs = [], []
    try:
        if not args.dry_run:
            gpu = bench.RoutedDevice(control)
            if "9070 XT" not in gpu.name:
                raise ValueError(gpu.name)
            launch = bench.bind(gpu, control, abis, handles)
            monitor = Path(bench.load(args.root/"v35.json")["telemetry"])
            mon = threading.Thread(target=bench.monitor, args=(stop, monitor, out), daemon=True)
            mon.start()
        with (out/"runs.jsonl").open("x", encoding="utf8") as trace:
            previous = None
            for info, arms in cases:
                key = info["model"], info["tensor"]
                if key != previous:
                    fmt, r, k, w, _ = bench.read(assets[key[0]], key[1], gguf)
                    if (fmt, r, k) != (info["fmt"], info["rows"], info["k"]):
                        raise ValueError("GGUF matrix mismatch")
                    previous, digest = key, bench.digest(w)
                x = bench.activation(args.seed, info["layer"], k, r, info["t"])
                info.update(input_sha256=bench.digest(x), weight_sha256=digest,
                            projection_control_sha256=plan["modules"][str(arms["fp"].module)],
                            pack_sha256=plan["modules"][str(control)])
                inputs.append(info)
                if gpu:
                    block = bench.measure(gpu, launch, control, arms, isa, trace, info, w, x,
                                          args.rounds, args.include_pack)
                    rows.extend(block)
                    print(info["case"], info["t"], [(row["mode"], round(row["vs_fp"], 3))
                          for row in block if row["stage"] == "matrix"], flush=True)
                else:
                    print(key, info["fmt"], k, r, info["t"], "checked")
    finally:
        stop.set()
        if mon:
            mon.join(5)
        try:
            bench.write(out/"inputs.csv", inputs)
            bench.write(out/"summary.csv", rows)
            bench.write(out/"raw.csv", list(bench.raw_table(out/"runs.jsonl")))
        finally:
            if gpu:
                for path, handle in handles.items():
                    if path != control:
                        gpu.call("hipModuleUnload", handle)
                gpu.close()
    done = dict(dry_run=args.dry_run, elapsed_s=time.time()-start, cases=len(cases), rows=len(rows),
                hashes={p.name: bench.sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out/"complete.json").write_text(json.dumps(done, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--module", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cases", default=SCREEN, help=", ".join(SHAPES))
    p.add_argument("--variants", default="all", help=", ".join(TILES))
    p.add_argument("--tokens", default="1024")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--index", type=int, default=0, help="index among matching layer tensors")
    p.add_argument("--seed", type=int, default=30901)
    p.add_argument("--gguf-py", type=Path, default=Path("F:/AI/llama.cpp/gguf-py"))
    p.add_argument("--include-pack", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    run(p.parse_args())
