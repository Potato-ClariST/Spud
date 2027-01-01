"""Compare descriptor schedules with V1 inline and both linked controls."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median, stdev
import sys
import threading
import time

import balance
from balance import b, metadata, signatures

ORDERS = ("mirror", "four", "rotate", "reverse")


def inspect(folder):
    entries = b.read(folder / "modules.csv")
    for row in entries:
        if b.sha(row["Path"]) != row["Hash"].lower():
            raise ValueError("modified build reference: " + row["Path"])
    base, abi1, rows = balance.inspect(Path(entries[0]["Path"]).parent)
    rows = [r for r in rows if r["kernel"].startswith("balanced_inline_")]
    module = folder / "weave.hsaco"
    notes = module.with_suffix(".notes").read_text()
    code = module.with_suffix(".isa").read_text()
    abi2 = signatures(notes)
    data = metadata(notes)
    for q in (10, 12):
        for mode in ORDERS:
            symbol = f"weave_{mode}_{q}"
            rec = data[symbol]
            body = code.split("<"+symbol+">:", 1)[1].split("\n\n", 1)[0]
            row = dict(kernel=symbol, wave=rec["wavefront_size"], vgpr=rec["vgpr_count"], sgpr=rec["sgpr_count"],
                       lds=rec["group_segment_fixed_size"], private=rec["private_segment_fixed_size"],
                       spill=rec["vgpr_spill_count"]+rec["sgpr_spill_count"],
                       scratch=body.count("scratch_"), wmma=body.count("v_wmma_i32_16x16x16_iu8"),
                       global_load=body.count("global_load"), waits=body.count("s_wait_loadcnt"))
            if (row["wave"] != 32 or not row["wmma"] or "v_wmma_f32" in body
                    or row["spill"] or row["private"] or row["scratch"]
                    or abi2[symbol] != abi1[f"balanced_inline_{q}"]):
                raise ValueError(f"review candidate {row}")
            rows.append(row)
    return (base, module), {r["kernel"]: (abi1 if r["kernel"].startswith("balanced") else abi2)[r["kernel"]]
                            for r in rows}, rows


def prepare(gpu, handles, info, x, groups, inv, weights, resources):
    extra = {k: [] for k in ("inline", *ORDERS)}

    def bind(name, *args):
        original = gpu.module
        try:
            if name.startswith("input_fast_"):
                suffix = name[-2:]
                for mode in extra:
                    gpu.module = handles[1 if mode == "inline" else 2]
                    prefix = "balanced_" if mode == "inline" else "weave_"
                    fn = gpu.kernel(prefix+mode+"_"+suffix, *args)
                    resources[fn.name]["blocks_per_cu_limit"] = fn.blocks_per_cu
                    extra[mode].append(fn)
            gpu.module = handles[0]
            return gpu.kernel(name, *args)
        finally:
            gpu.module = original

    # Reuse the original driver to allocate, upload and set every argument.
    plan, outputs = b.prepare(gpu, bind, info, x, groups, inv, weights)
    jobs = {k: plan["all"][k] for k in b.ARMS}
    jobs.update({k: [jobs["int8"][0], *v] for k, v in extra.items()})
    if any(len(v) != len(groups)+1 for v in jobs.values()):
        raise ValueError("launch mismatch")
    return jobs, outputs


def summarize(info, jobs, times):
    paired, summary = balance.summarize(info, jobs, times)
    for row in summary:
        mode = row["mode"]
        if mode not in ORDERS:
            continue
        ratios, delta = [], []
        order_ratios = {"AB": [], "BA": []}
        for i in range(b.ROUNDS):
            a, c = times["all", "inline", i], times["all", mode, i]
            names = b.order(jobs, i)
            order = "AB" if names.index("inline") < names.index(mode) else "BA"
            ratios.append(a/c)
            delta.append(a-c)
            order_ratios[order].append(a/c)
            paired.append(dict(fmt=info["fmt"], t=info["t"], layer=info["layer"], split=info["split"],
                               capture_sha256=info["capture_sha256"], base="inline", candidate=mode,
                               block=i+1, order=order, a_us=a, b_us=c, ratio=a/c, saved_us=a-c))
        row.update(vs_inline=median(ratios), lo_inline=min(ratios), hi_inline=max(ratios),
                   sd_inline=stdev(ratios), saved_us_inline=median(delta),
                   wins_inline=sum(v > 1 for v in ratios), ab_inline=median(order_ratios["AB"]),
                   ba_inline=median(order_ratios["BA"]))
    return paired, summary


def main(root, folder, out, gguf_path, dry_run):
    out.mkdir(parents=True)
    start = time.time()
    linked, abi, refs, asset = b.inputs(root)
    modules, extra_abi, isa = inspect(folder)
    abi.update(extra_abi)
    resources = {r["kernel"]: r for r in isa}
    gguf = b.reader(gguf_path)
    prev = root / "pipeline/resident"
    done = b.load(prev / "complete.json")
    if done["measured"] != 16 or done["hashes"]["slabs.csv"] != b.sha(prev / "slabs.csv"):
        raise ValueError("invalid fixed-route references")
    refs_by_slab = {(r["capture_sha256"], int(r["slab"])): r for r in b.read(prev / "slabs.csv")}
    manifest = dict(command=sys.argv, start_unix=start, dry_run=dry_run, driver=b.sha(__file__),
                    helpers=[b.sha(v.__file__) for v in (b, balance)], linked=b.sha(linked),
                    inline=b.sha(modules[0]), weave=b.sha(modules[1]), model_revision=asset["revision"],
                    model_manifest_sha256=asset["sha256"], slab_refs=done["hashes"]["slabs.csv"],
                    primary="paired host_us vs balanced_inline", rounds=b.ROUNDS,
                    pack_once=True, pcie_timed=False, descriptor_order_timed=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    gpu, thread, stop = None, None, threading.Event()
    handles, cases, pairs, summary = [], [], [], []
    try:
        if not dry_run:
            gpu = b.RoutedDevice(root / "direct/linked/kernels.hsaco")
            if "9070 XT" not in gpu.name:
                raise ValueError(gpu.name)
            for path in (linked, *modules):
                handle = b.P()
                gpu.call("hipModuleLoad", ct.byref(handle), os.fsencode(path))
                handles.append(handle)
            gpu.abi.update(abi)
            telemetry = Path(b.load(root / "v35.json")["telemetry"])
            thread = threading.Thread(target=b.monitor, args=(stop, telemetry, out), daemon=True)
            thread.start()
        with (out / "timings.jsonl").open("x", encoding="utf8") as stream:
            for path, layer, split in b.cases(root):
                if int(path.name.split("-")[1]) not in b.LENGTHS:
                    continue
                info, slabs, x, groups, inv, weights, hashes = b.capture(path, layer, split, gguf, asset, refs)
                prev_rows = [refs_by_slab[info["capture_sha256"], i] for i in range(len(slabs))]
                for current, old in zip(slabs, prev_rows, strict=True):
                    if any(current[k] != old[k] for k in ("desc_sha256", "pairs_sha256", "experts_sha256")):
                        raise ValueError("routing changed")
                if gpu:
                    jobs, outputs = prepare(gpu, handles, info, x, groups, inv, weights, resources)
                    balance.validate(gpu, jobs, outputs, hashes, prev_rows)
                    times = b.measure(gpu, {"all": jobs}, info, stream)
                    p, s = summarize(info, jobs, times)
                    gpu.clear()
                    pairs.extend(p)
                    summary.extend(s)
                cases.append(info)
                print(info["fmt"], info["t"], info["layer"], flush=True)
        if len(cases) != 16 or len({r["capture_sha256"] for r in cases}) != 16:
            raise ValueError("unexpected capture set")
    finally:
        stop.set()
        if thread:
            thread.join(5)
        for name, data in (("isa", isa), ("captures", cases), ("summary", summary), ("paired", pairs)):
            b.write(out / (name+".csv"), data)
        if gpu:
            for handle in handles:
                gpu.call("hipModuleUnload", handle)
            gpu.close()
    done = dict(elapsed_s=time.time()-start, gpu=gpu.name if gpu else "N/A", dry_run=dry_run,
                captures=len(cases), measured=len(summary), guard_bytes=256,
                outputs_per_mode=sum(r["pairs"]*512 for r in cases) if gpu else 0,
                hashes={p.name: b.sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    (out / "complete.json").write_text(json.dumps(done, indent=2), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--module", type=Path, required=True, help="Build-Weave output directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gguf-py", type=Path, default=Path("F:/AI/llama.cpp/gguf-py"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    main(args.root.resolve(), args.module.resolve(), args.out.resolve(), args.gguf_py, args.dry_run)
