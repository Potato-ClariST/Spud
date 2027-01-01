"""One uncached inventory answer with optional matched DFlash-2 replay.

Use a fresh directory. Each model is loaded separately. The Qwen4 options
are the same as check_draft_window. No optimizer profile is read or changed.
"""
import argparse
import json
import time
from pathlib import Path

from check_draft_window import command as qwen
from muse.serve import command, open_worker, require
from nemochonk.inventory import WARM, inventory, turn


def settings(args, draft, lookup=False):
    if args.family == "Qwen4":
        require(args.gpu_experts, "specify --gpu-experts for Qwen4")
        args.dflash2 = draft
        flags = qwen(args, "adaptive" if draft else "plain")
        return flags if draft else flags + ["--no-mtp"]
    flags = ["--ctx", str(args.ctx), "--host-headroom-mib", "2048", "--no-profile",
             "--prefill-chunk", str(args.tile)]
    if args.family == "NemoChonk":
        flags += ["--gpu-mib", str(args.gpu_mib)]
    if draft:
        flags += ["--dflash2", str(draft)]
        if args.dflash_q8:
            flags += ["--dflash-q8"]
        if args.adaptive_window:
            flags += ["--adaptive-window"]
        if args.dflash_shortlist:
            flags += ["--dflash-shortlist"]
    elif lookup:
        flags += ["--ngram"]
    return command(str(args.cli), str(args.model), *flags)


def run(args, draft, out, control, *, lookup=False):
    cmd = settings(args, draft, lookup)
    mode = "dflash2" if draft else "ngram" if lookup else "off"
    print("Starting", draft or mode, flush=True)
    result = {}
    with open_worker(cmd, out) as worker:
        (out / "command.json").write_text(json.dumps(cmd), encoding="utf8")
        for key, prompt, n in [("warm", WARM, 64), ("inventory", inventory(), 2048)]:
            stamps = {}

            def observe(frame, start):
                i = frame.get("progress", {}).get("generated", 0)
                if i:
                    stamps.setdefault(i, time.perf_counter() - start)

            row = turn(worker, args.family, prompt, n, on_frame=observe)
            (out / f"{key}.json").write_text(json.dumps(row, indent=2), encoding="utf8")
            (out / f"{key}-times.json").write_text(json.dumps(stamps), encoding="utf8")
            m = row["worker"]
            require(m["speculation"] == mode, "speculation")
            require(row["finish"] == "stop" and row["has_answer"], "incomplete reply")
            if key == "inventory" and draft:
                stats = m["dflash2"] if args.family == "Qwen4" else m["lookup"]
                require(0 < stats["accepted"] <= stats["proposed"], "draft unused")
                timing = stats if args.family == "Qwen4" else stats["flash"]
                require(0 < timing["rounds"] < m["generated"], "no verified round")
            if control:
                for field in ["request_sha256", "channels_sha256", "usage", "finish"]:
                    require(row[field] == control[key][field], f"{key} {field} mismatch")
                if "tokens_sha256" in m:
                    require(m["tokens_sha256"] == control[key]["worker"]["tokens_sha256"], "IDs")
            print(key, m["prompt"], m["generated"], round(m["prefill_tps"], 2),
                  round(m["ttft_s"], 3), round(m["decode_tps"], 2), flush=True)
            result[key] = row
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ["cli", "model", "out"]:
        p.add_argument("--" + option, type=Path, required=True)
    p.add_argument("--family", required=True, choices=["Qwen4", "Dense", "NemoChonk"])
    p.add_argument("--draft", type=Path, action="append", default=[])
    p.add_argument("--dflash-q8", action="store_true")
    p.add_argument("--adaptive-window", action="store_true")
    p.add_argument("--dflash-shortlist", action="store_true")
    p.add_argument("--ngram", action="store_true", help="include a separate direct lookup control")
    p.add_argument("--repeats", type=int, default=1, help="fresh worker per draft and repeat")
    p.add_argument("--gpu-experts", type=int)
    p.add_argument("--gpu-mib", type=int, default=12800)
    p.add_argument("--tile", type=int)
    p.set_defaults(automatic=False, trust_verified=False, ctx=16384, queue=16)
    opts = p.parse_args()
    if opts.repeats < 1:
        p.error("--repeats must be positive")
    if opts.dflash_q8 and (opts.family != "NemoChonk" or any(not d.is_dir() for d in opts.draft)):
        p.error("--dflash-q8 needs Nano BF16 directories")
    if opts.adaptive_window and opts.family != "NemoChonk":
        p.error("--adaptive-window here selects the Nano policy. Qwen4 already uses adaptive.")
    if opts.family == "Qwen4" and (opts.ngram or opts.dflash_shortlist):
        p.error("use direct targets for --ngram and --dflash-shortlist in this test")
    if not opts.draft and (opts.dflash_q8 or opts.adaptive_window or opts.dflash_shortlist):
        p.error("specify --draft for DFlash options")
    if opts.tile is None:
        opts.tile = 2048 if opts.family == "Dense" else 4096
    opts.out.mkdir(parents=True)
    baseline = run(opts, None, opts.out / "plain", None)
    if opts.ngram:
        run(opts, None, opts.out / "ngram", baseline, lookup=True)
    for trial in range(opts.repeats):
        suffix = f"-run{trial + 1}" if opts.repeats > 1 else ""
        for i, path in enumerate(opts.draft):
            run(opts, path, opts.out / f"draft-{i+1}{suffix}", baseline)
