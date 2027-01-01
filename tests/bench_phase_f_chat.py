"""Uncached bilingual Balanced streaming controls. Preserve both response channels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

from bench_phase_f import GATE, series
from bench_sources import COMMON, recorded_kernels, require, require_recorded
from check_context_limit import server, streaming
from check_draft_window import reply


def requests(top_k=20, frequency_penalty=0.0, presence_penalty=0.0):
    zh = json.loads((Path(__file__).resolve().parents[1] / "docs/results/zh-depth-prompts.json").read_bytes())
    prompts = [
        ("warm", "Describe the changing light over a city harbour at dawn in 150 words."),
        ("en-story", "Write a short story of 500 to 600 words about a daughter helping her father close "
         "his watch repair shop. They remember a watch without hands differently. Show the conflict in "
         "action and dialogue. Output only the story."),
        ("hk-story", zh["shop"]),
        ("en-reason", "A ferry leaves every 24 minutes starting at 07:06. It takes 17 minutes to cross "
         "the harbour. The walk to the bus stop takes eight minutes. Buses leave every 20 minutes from "
         "07:10 and take 26 minutes. You must arrive at least three minutes before the bus departs. "
         "Find the last ferry that lets you arrive by 09:30. Show why the next ferry fails."),
        ("hk-reason", zh["ferry"]),
    ]
    for name, text in prompts:
        reasoning = name.endswith("reason")
        body = dict(model="spud", stream=True, temperature=0.7, top_p=0.9, min_p=0,
                    frequency_penalty=frequency_penalty, presence_penalty=presence_penalty,
                    seed=42, mtp_sampling=True,
                    stream_options=dict(include_usage=True, include_timings=True),
                    reasoning_effort="high" if reasoning else "off",
                    max_tokens=128 if name == "warm" else 8192 if reasoning else 2048,
                    messages=[dict(role="user", content=text)])
        if top_k is not None:
            body["top_k"] = top_k
        yield name, body


def worker(cli, pack, folder, flags, *, top_k=20, frequency_penalty=0.0, presence_penalty=0.0,
           allow_host_fallback=False):
    folder.mkdir(parents=True)
    log = folder / "worker.log"
    command = [cli, "serve", "--port", "0", "--model", pack, *COMMON, *GATE,
               "--mtp-2", "--mtp-adaptive-vocab", *recorded_kernels(cli), *flags]
    turns = {}
    with patch.dict(os.environ, LOCALAPPDATA=str(folder.resolve())), server(command, log) as (port, key):
        for name, body in requests(top_k=top_k, frequency_penalty=frequency_penalty,
                                   presence_penalty=presence_penalty):
            frames = streaming(port, key, body)
            turns[name] = dict(digest=reply(frames), prefill_tps=frames[-1]["timings"]["prefill_tps"])
            print(folder.name, name, turns[name]["digest"][:12], flush=True)
    require_recorded(log)
    metrics = [json.loads(s[8:]) for s in log.read_text(encoding="utf8").splitlines() if s.startswith("Metrics ")]
    for (name, turn), m in zip(turns.items(), metrics, strict=True):
        turn["gpu_sampling"] = bool(m["gpu_sampling"])
        if "--gpu-sampling" in flags and not allow_host_fallback:
            require(m["gpu_sampling"], "inactive device sampling")
        if "--window-cache" in flags:
            turn["window_cache"] = m["window_cache"]
        require(m["speculation"] == "mtp-2" and not m["greedy"] and m["cached"] == 0
                and m["ctx"] == 262144 and m["kv_k"] == m["kv_v"] == "q8"
                and m["min_host_free"] >= m["host_headroom"] == 2048 << 20
                and m["min_dxgi_margin"] > 0 and m["startup_min_gpu_gb_s"] >= 400, "invalid turn")
        turn.update({key: m[key] for key in ("prompt", "generated", "ttft_s", "decode_tps", "p95_ms",
                                             "total_s", "mapped_triples", "mapped_bytes", "mtp")})
    return turns


def parse_top_k(value):
    if value.lower() in ("none", "omit"):
        return None
    parsed = int(value)
    if not (0 <= parsed <= 1024):
        raise argparse.ArgumentTypeError("top_k must be in 0..=1024 or 'omit'")
    return parsed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cli", "pack", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--lever", choices=["gpu-sampling", "window-cache", "gpu-top20", "decode-promote"])
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--top-k", type=parse_top_k, default=20)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--allow-host-fallback", action="store_true")
    args = parser.parse_args()
    paired = args.candidate or args.lever
    if paired and args.pairs < 3:
        parser.error("at least three pairs")
    args.out.mkdir(parents=True)
    os.environ["PATH"] = os.environ["SYSTEMROOT"] + "/System32"
    for var in ("HIP_PATH", "ROCM_PATH", "VIRTUAL_ENV", "SPUD_API_KEY", "GPU_RESOURCE_CACHE_SIZE"):
        os.environ.pop(var, None)
    reference = None
    for pair, side in (series(args.pairs) if paired else [(1, "A")]):
        binary = (args.candidate or args.cli) if side == "B" else args.cli
        flags = ["--" + args.lever] if side == "B" and args.lever else []
        turns = worker(binary, args.pack, args.out / f"{pair}{side}", flags,
                       top_k=args.top_k, frequency_penalty=args.frequency_penalty,
                       presence_penalty=args.presence_penalty,
                       allow_host_fallback=args.allow_host_fallback)
        row = dict(pair=pair, side=side, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                   turns=turns, flags=flags, top_k=args.top_k,
                   frequency_penalty=args.frequency_penalty,
                   presence_penalty=args.presence_penalty)
        with (args.out / "runs.jsonl").open("a", encoding="utf8") as output:
            print(json.dumps(row, allow_nan=False), file=output)
        digests = {k: v["digest"] for k, v in turns.items()}
        if reference is None:
            reference = digests
        require(reference == digests, "sampled response drift")
