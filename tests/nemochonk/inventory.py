"""Measure one uncached inventory task, with IQ2_S as the Nano baseline."""
import argparse
import csv
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_context_limit import streaming
from muse.serve import command, open_worker, require


NANO = "NemoChonk-Nano-95B-A7B-Preview"
IQ2 = f"GSQ-RCO-IQ2_S/{NANO}-GSQ-RCO-IQ2_S.gguf"
Q4 = f"UD-Q4_K_XL/{NANO}-UD-Q4_K_XL-00001-of-00002.gguf"
MUSE = "Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf"
WARM = "Give just the result of 9 + 4 as a number."


def inventory():
    table = "\n".join(
        f"item-{i:04d} count={(37*i+3) % 251} reserve={(17*i+13) % 59}" for i in range(260)
    )
    return (
        "This is a reproducible inventory export. Read the last two relevant lines and keep the IDs as strings.\n"
        + table
        + "\nGive an idiomatic Python 3 function that parses this format and returns the available units by ID. "
        "Skip blank lines, reject duplicate IDs, and floor each difference at zero. Give three pytest cases "
        "using item-0258, item-0259, and a duplicate. Explain which edge each test covers. Use fewer than 350 words."
    )


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def turn(worker, family, text, limit, *, on_frame=None):
    worker.idle()
    body = dict(model="spud", messages=[dict(role="user", content=text)], max_tokens=limit,
                seed=42, temperature=0, reasoning_effort="low", stream=True,
                stream_options=dict(include_usage=True, include_timings=True, live_timings=True))
    start = time.perf_counter()
    observe = {} if on_frame is None else dict(on_frame=lambda frame: on_frame(frame, start))
    frames = streaming(worker.port, worker.headers["Authorization"].removeprefix("Bearer "), body, **observe)
    elapsed = time.perf_counter() - start
    choices = [choice for frame in frames for choice in frame.get("choices", [])]
    channels = ["".join(c["delta"].get(k) or "" for c in choices)
                for k in ("reasoning", "reasoning_content", "content")]
    metrics = worker.event("Metrics" if family == "Qwen4" else f"{family} metrics")
    usage, timings = frames[-1]["usage"], frames[-1]["timings"]
    require(timings["speculation"] == metrics["speculation"], "final speculation mode")
    require(all(f["progress"]["speculation"] == metrics["speculation"]
                for f in frames if "progress" in f), "live speculation mode")
    require(metrics["prompt"] == usage["prompt_tokens"] and
            metrics["generated"] == usage["completion_tokens"], "usage mismatch")
    require(metrics["cached"] == usage["prompt_tokens_details"]["cached_tokens"] == 0, "cached input")
    require(0 < metrics["total_s"] <= elapsed, "worker time outside request")
    require(metrics["kv_k"] == metrics["kv_v"] == "q8" and metrics["ctx"] == 16384, "KV configuration")
    # Qwen4 publishes prefill on the final SSE frame only.
    if family == "Qwen4":
        metrics.setdefault("prefill_tps", timings["prefill_tps"])
    require(metrics["prefill_tps"] > 0 and abs(timings["prefill_tps"] - metrics["prefill_tps"]) < 1e-3,
            "prefill rate")
    if metrics["generated"] > 1:
        require(metrics["decode_tps"] > 0 and abs(timings["decode_tps"] - metrics["decode_tps"]) < 1e-3,
                "decode rate")
    return dict(request_sha256=digest(body), channels_sha256=digest(channels),
                answer_sha256=hashlib.sha256(channels[-1].encode()).hexdigest(),
                finish=choices[-1].get("finish_reason"), has_answer=bool(channels[-1].strip()),
                client_s=elapsed, usage=usage, timings=timings, worker=metrics)


def placement(startup, metrics, gpu_mib=13824):
    require(startup["overhead"]["tile"] == metrics["tile"] == 4096, "Nano prefill tile")
    require(0 < metrics["gpu_allocated"] == startup["gpu_allocated"] <= gpu_mib * 2**20, "Nano GPU budget")
    require(metrics["weights"] == startup["weights"] and startup["vram_experts"] >= 0, "Nano placement")


def measure(args, cli_hash, name, model, depth):
    folder = args.out / name
    family = "Dense" if name == "muse" else "NemoChonk"
    flags = ["--ctx", "16384", "--host-headroom-mib", "2048", "--no-profile"]
    if family == "NemoChonk":
        flags += ["--gpu-mib", str(args.gpu_mib), "--prefill-chunk", "4096"]
        if depth:
            flags += ["--mtp", str(args.models / NANO / f"mtp-{NANO}-Q8_0.gguf"), "--mtp-depth", "1"]
        else:
            flags += ["--no-mtp"]
    print("Starting", name, model.name, flush=True)
    with open_worker(command(str(args.cli), str(model), *flags), folder) as worker:
        startup = worker.event(f"{family} startup")
        require(startup["audit"], "placement audit")
        data = dict(case=name, cli=cli_hash, model=model.name, startup=startup, ready_s=worker.ready)
        for key, text, limit in [("warm", WARM, 64), ("inventory", inventory(), 2048)]:
            row = turn(worker, family, text, limit)
            data[key] = row
            (folder / "checks.json").write_text(json.dumps(data, indent=2), encoding="utf8")
            m = row["worker"]
            require(m["speculation"] == ("companion" if depth else "off"), "speculation mode")
            require(m.get("mtp_depth", 0) == depth, "companion depth")
            if family == "NemoChonk":
                placement(startup, m, args.gpu_mib)
                require(re.fullmatch("[0-9a-f]{64}", m.get("tokens_sha256", "")), "generated ID digest")
            if key == "warm":
                require(row["finish"] == "stop" and row["answer_sha256"] == hashlib.sha256(b"13").hexdigest(),
                        "expected 13 for warm-up")
            else:
                require(row["finish"] == "stop" and row["has_answer"] and m["generated"] > 1,
                        "incomplete inventory reply")
                if family == "NemoChonk":
                    stats = m["mtp"]
                    require(bool(stats["steps"]) == bool(depth), "companion use")
                    require(stats["proposed"] == stats["checked"] == [stats["steps"], 0, 0, 0],
                            "unexpected proposal counts")
                    require(0 <= stats["accepted"][0] <= stats["steps"] and not any(stats["accepted"][1:]),
                            "unexpected acceptance counts")
                print(name, m["prompt"], m["generated"], "prefill", round(m["prefill_tps"], 2),
                      "decode", round(m["decode_tps"], 2), "client", round(row["client_s"], 3), flush=True)
        return data


def check_pair(plain, draft):
    for key in ["warm", "inventory"]:
        a, b = plain[key], draft[key]
        for field in ["request_sha256", "channels_sha256", "usage", "finish"]:
            require(a[field] == b[field], f"{key} {field} mismatch")
        require(a["worker"]["tokens_sha256"] == b["worker"]["tokens_sha256"], f"{key} generated IDs")


def result(data):
    row = data["inventory"]
    m = row["worker"]
    weights = data["startup"]["weights"]
    stats = m.get("mtp", {})
    return dict(case=data["case"], model=data["model"], mtp_depth=m.get("mtp_depth", 0),
                prompt=m["prompt"], cached=m["cached"], generated=m["generated"],
                prefill_tps=m["prefill_tps"], decode_tps=m["decode_tps"], ttft_s=m["ttft_s"],
                client_s=row["client_s"], ready_s=data["ready_s"], finish=row["finish"],
                mtp_steps=stats.get("steps", ""), mtp_accepted=sum(stats.get("accepted", [])) if stats else "",
                tile=data["startup"]["overhead"]["tile"], gpu_allocated=data["startup"]["gpu_allocated"],
                vram_experts=data["startup"].get("vram_experts", ""),
                vram_bytes=weights["vram"], mapped_bytes=weights["mapped"], pageable_bytes=weights["pageable"],
                request_sha256=row["request_sha256"], channels_sha256=row["channels_sha256"],
                tokens_sha256=m.get("tokens_sha256", ""), cli_sha256=data["cli"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Parent of the model directories")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--gpu-mib", type=int, default=13824)
    parser.add_argument("--cache-percent", type=int, default=0)
    parser.add_argument("--include-q4", action="store_true")
    parser.add_argument("--include-muse", action="store_true")
    args = parser.parse_args()
    # Pin the baseline to the ordinary tier plan without per-kernel barriers.
    os.environ["SPUD_NC_CACHE_PERCENT"] = str(args.cache_percent)
    os.environ.pop("SPUD_PROFILE_NEMOCHONK", None)
    cli_hash = hashlib.sha256(args.cli.read_bytes()).hexdigest()
    args.out.mkdir(parents=True)
    rows, failures = [], []
    cases = []
    if args.include_muse:
        cases.append(("muse", args.models / MUSE, [0]))
    if args.include_q4:
        cases.append(("q4", args.models / NANO / Q4, [0, 1]))
    cases.append(("iq2", args.models / NANO / IQ2, [0, 1]))
    for label, model, depths in cases:
        pair = []
        for depth in depths:
            name = label if label == "muse" else f"{label}-mtp{depth}"
            try:
                data = measure(args, cli_hash, name, model, depth)
                pair.append(data)
                rows.append(result(data))
            except Exception as exc:
                failures.append((name, exc))
                print("Failed", name, type(exc).__name__, flush=True)
        if len(pair) == 2:
            try:
                check_pair(*pair)
            except ValueError as exc:
                failures.append((label, exc))
                print("Failed", label, exc, flush=True)
    if failures:
        raise RuntimeError(f"Failed cases {[name for name, _ in failures]}") from failures[0][1]
    with (args.out / "inventory.csv").open("w", newline="", encoding="utf8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
