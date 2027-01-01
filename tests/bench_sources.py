"""Round 4B. Alternate v2 and direct GGUF in isolated, fully verified workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time
from unittest.mock import patch

import check_dynamic_experts as replay
from check_context_limit import logged_kernels, server

COMMON = """--no-profile --ctx 262144 --gpu-experts 2370 --host-headroom-mib 2048 --host-mib 24576
    --stream-experts --wide-experts --stage-16 --packed-kv --fused-decode
    --device-routing --kv-k q8 --kv-v q8 --gpu-prompt-groups --check-bandwidth
    --elastic-experts --rolling-experts --map-embedding --threads 8
    --prefill-chunk 4608 --ple-queue-depth 16""".split()


def require(test, message):
    if not test:
        raise ValueError(message)


def record(path, prefix):
    lines = path.read_text(encoding="utf8", errors="replace").splitlines()
    return json.loads(next(line[len(prefix):] for line in reversed(lines) if line.startswith(prefix)))


def recorded_kernels(cli):
    """The published answers of these fixed placements come from the Q8 prompt
    kernels. Newer builds need a switch for them, older ones have no other."""
    usage = subprocess.run([cli, "serve", "--help"], capture_output=True, text=True, encoding="utf8", check=True).stdout
    return ["--q8-prompt"] if "--q8-prompt" in usage else []


def require_recorded(log):
    """Every request of this worker log ran the kernels of recorded_kernels()."""
    kernels = logged_kernels(log.read_text(encoding="utf8", errors="replace").splitlines())
    require(kernels == "q8", "not the prompt kernels of the published answers")


def worker(args, label, source, mode, *, flags=(), probe_bytes=0, gpu_experts=2370):
    folder = (args.out / label).resolve()
    folder.mkdir(parents=True)
    path = folder / "worker.log"
    common = list(COMMON)
    if gpu_experts != 2370:
        common[common.index("--gpu-experts") + 1] = str(gpu_experts)
    common += recorded_kernels(args.cli)
    model = [args.pack] if source == "v2" else [args.gguf, "--ple", args.pack.with_suffix(".spudple")]
    command = [args.cli, "serve", "--port", "0", "--model", *model, *common, *flags]
    if mode == "mtp-2":
        command += ["--mtp-2", "--mtp-adaptive-vocab"]
    started = time.monotonic()
    with patch.dict(os.environ, LOCALAPPDATA=str(folder)), server(command, path) as (port, key):
        ready = time.monotonic() - started
        alloc = record(path, "Startup allocations ")
        require(alloc["owners"]["gpu_fixed"] == alloc["reserved"]["gpu_required"], "GPU charge mismatch")
        result = dict(label=label, source=source, mode=mode, common=common, ready_s=ready,
                      verify_s=record(path, "Pack verification " if source == "v2" else "GGUF verification ")["verify_s"],
                      load_s=record(path, "Startup timing ")["load_and_probe_s"],
                      weights_s=record(path, "Startup weights ")["elapsed_s"],
                      min_gbps=record(path, "Startup bandwidth ")["min_gpu_gb_s"],
                      owners=alloc["owners"], reserved=alloc["reserved"])
        if args.allocations:
            return result
        body = replay.request(replay.FIXTURE)
        warm = dict(body, max_tokens=4096, messages=[dict(role="user", content=(
            "Count from 1 to 100 in ascending order as a single line of numbers separated by a comma and a space. "
            "Output only the numbers and separators."))])
        with patch.dict(os.environ, SPUD_API_KEY=key):
            opts = argparse.Namespace(port=port, log=path, plain=mode == "off")
            result["warmup"] = replay.replay(opts, warm, control=True)["answer_sha256"]
            for name, cached in (("cold", 0), ("retry", 69998)):
                turn = replay.replay(opts, body)
                m = record(path, "Metrics ")
                require(m["cached"] == cached and m["prompt"] == 69999 and m["generated"] == turn["usage"]["completion_tokens"],
                        "incorrect prompt cache or output count")
                require(m["host_headroom"] == 2048 << 20 and m["min_host_free"] >= m["host_headroom"]
                        and m["min_dxgi_margin"] > 0 and m["gpu_experts"] == gpu_experts and m["threads"] == 8
                        and m["ple_queue_depth"] == 16 and m["prefill_tile"] == 4608
                        and m["gpu_allocated"] == alloc["owners"]["gpu_fixed"] + probe_bytes
                        and m["host_experts"] == alloc["owners"]["host_experts"], "invalid live allocation or settings")
                if name == "cold" and mode == "mtp-2":
                    result["reference"] = replay.reference(turn)
                    require((result["reference"] or "").endswith(" q8"), "not the reference answer of the Q8 kernels")
                    if result["reference"].startswith("UD-Q4_K_XL"):
                        result["missed_speed_targets"] = replay.check_q4xl_target(turn)
                r = {k: m[k] for k in ("ttft_s", "total_s", "decode_tps", "generated", "mapped_bytes",
                                      "mapped_triples", "prefill_ple_wait_s", "min_host_free", "min_dxgi_margin")}
                r.update(prefill_tps=turn["timings"]["prefill_tps"], cached=cached, sha256=turn["answer_sha256"])
                if flags:
                    r["prefill_stream"] = m["prefill_stream"]
                    if "--gpu-sampling" in flags:
                        require(m["gpu_sampling"] and not m["greedy"], "inactive device sampling")
                    if "--paired-mmq" in flags and not cached:
                        r["expert_mmq"] = m["expert_mmq"]
                    if "--replay-delta" in flags:
                        r["delta_reclaimed_bytes"] = m["delta_reclaimed_bytes"]
                        require(r["delta_reclaimed_bytes"] > 0, "no borrowed images")
                    if "--window-cache" in flags:
                        require(m["window_cache"]["hits"] > 0, "inactive window cache")
                        r["window_cache"] = m["window_cache"]
                    if "--prefill-loan" in flags and not cached:
                        r["workspace"] = record(path, "Prompt workspace ")
                        require(r["workspace"]["tile"] > m["prefill_tile"], "inactive loan")
                if mode == "mtp-2":
                    stats = m["mtp"]
                    rounds = sum(stats["accepted"])
                    r.update(accepted=stats["accepted"], delivered_per_round=(m["generated"] - 1) / rounds,
                             verify_s=stats["verify_s"], draft_s=stats["draft_s"])
                result[name] = r
                print(label, name, json.dumps(r), flush=True)
        require(answer(result["cold"]) == answer(result["retry"]), "retry output differs")
        require_recorded(path)
        return result


def answer(turn):
    return turn["sha256"], turn["generated"]


def check(rows, row):
    # The quick check runs worker() alone and takes either pack.
    require(row.get("reference") in (None, "UD-Q4_K_XL q8"), "the paired series is for UD-Q4_K_XL")
    for other in rows:
        if row["mode"] != other["mode"]:
            continue
        # Records from before the FP16 prompt kernels ran with COMMON.
        require(row.get("common", COMMON) == other.get("common", COMMON), f"flags changed in {row['label']}")
        for key in ("owners", "reserved", "warmup"):
            require(row.get(key) == other.get(key), f"{key} changed in {row['label']}")
        if "cold" in row:
            require(answer(row["cold"]) == answer(other["cold"]), "same-mode output differs")


def aggregate(rows):
    groups = {}
    for row in rows:
        name = row["mode"] + "/" + row["source"]
        for phase in ("startup", "cold", "retry"):
            values = row if phase == "startup" else row.get(phase, {})
            for key, value in values.items():
                if isinstance(value, (float, int)):
                    groups.setdefault(name + "/" + phase + "/" + key, []).append(value)
    return {key: dict(n=len(v), median=statistics.median(v), low=min(v), high=max(v)) for key, v in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "gguf", "pack", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--allocations", action="store_true", help="check one pair of MTP-2 live allocations only")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--extend", action="store_true", help="Append pairs to a completed series with the same binary")
    args = parser.parse_args()
    require(args.pairs >= 5, "at least five pairs required")
    digest = hashlib.sha256(args.cli.read_bytes()).hexdigest()
    rows = []
    first = 0
    if args.extend:
        require(not args.allocations, "only full series can be extended")
        from report_sources import audit
        rows = [json.loads(line) for line in (args.out / "runs.jsonl").read_text(encoding="utf8").splitlines()]
        first = audit(rows)["pairs_per_mode"]
        require(first < args.pairs and rows[0]["binary_sha256"] == digest, "same binary and more pairs required")
    else:
        args.out.mkdir(parents=True)
    for mode in (["mtp-2"] if args.allocations else ["mtp-2", "off"]):
        for pair in range(first, 1 if args.allocations else args.pairs):
            order = ["v2", "gguf"]
            for source in (reversed(order) if pair % 2 else order):
                label = f"{mode}-{pair+1}-{source}"
                print("Starting", label, flush=True)
                require(hashlib.sha256(args.cli.read_bytes()).hexdigest() == digest, "binary changed")
                row = worker(args, label, source, mode)
                row["binary_sha256"] = digest
                check(rows, row)
                with (args.out / "runs.jsonl").open("a", encoding="utf8") as stream:
                    print(json.dumps(row), file=stream)
                rows.append(row)
                (args.out / "summary.json").write_text(json.dumps(aggregate(rows), indent=2), encoding="utf8")
                print("Matched", label, flush=True)


if __name__ == "__main__":
    main()
