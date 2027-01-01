"""Paired cold Rust 70K trials with an isolated, frozen expert history."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

from check_dynamic_experts import FIXTURE, request


def trial(args, label, binary, extra, calibration=False):
    folder = (args.output / label).resolve()
    folder.mkdir(parents=True)
    if not calibration:
        shutil.copytree(args.output / "pilot" / "Spud", folder / "Spud")
    flags = """--no-profile --trust-verified --ctx 262144 --gpu-experts 2370
        --stream-experts --wide-experts --stage-16 --packed-kv --fused-decode
        --device-routing --kv-k q8 --kv-v q8 --mtp-2 --gpu-prompt-groups
        --elastic-experts --rolling-experts --mtp-adaptive-vocab --map-embedding
        --expert-history --threads 8 --prefill-chunk 4096 --ple-queue-depth 16""".split()
    cmd = [binary, "serve", "--model", args.model, "--port", "0", *flags, *extra]
    path = folder / "worker.log"
    env = dict(os.environ, LOCALAPPDATA=str(folder))
    for key in ["SPUD_API_KEY", "SPUD_DESKTOP_KEY"]:
        env.pop(key, None)
    with path.open("wb") as log:
        process = subprocess.Popen(cmd, env=env, stderr=log, stdout=log,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(900):
                lines = path.read_text(errors="replace").splitlines()
                ready = [line for line in lines if line.startswith("Serving spud on http://127.0.0.1:")]
                if ready:
                    break
                if process.poll() is not None:
                    raise RuntimeError(lines[-5:])
                time.sleep(0.2)
            else:
                raise TimeoutError(label)
            url = ready[-1].split()[-1]
            body = request(FIXTURE)
            body.pop("stream_options")
            body.update(stream=False, max_tokens=args.tokens if not calibration else 64)
            req = Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=300) as reply:
                data = json.load(reply)
            for _ in range(100):
                with urlopen(url + "/health", timeout=5) as reply:
                    if not json.load(reply)["busy"]:
                        break
                time.sleep(0.1)
            lines = path.read_text(errors="replace").splitlines()
            metrics = json.loads(next(x[8:] for x in lines if x.startswith("Metrics ")))
            assert metrics["cached"] == 0 and metrics["ctx"] == 262144
            assert metrics["host_headroom"] == 2048 << 20
            assert metrics["kv_k"] == metrics["kv_v"] == "q8"
            assert metrics["min_dxgi_margin"] > 0 and metrics["min_host_free"] >= 2048 << 20
            if not calibration:
                assert metrics["expert_history_seeded"]
            if args.candidate_defaults and not calibration:
                assert not metrics.get("gpu_top20")
                assert not any(x.startswith("Permanent expert slots") for x in lines)
            if extra:
                assert metrics["gpu_top20"]
                assert any(x.startswith("Permanent expert slots") for x in lines)
            result = {k: metrics[k] for k in ["prompt", "generated", "ttft_s", "decode_tps",
                "total_s", "min_host_free", "min_dxgi_margin", "mapped_bytes", "prefill_ple_wait_s"]}
            result["rounds"] = sum(metrics["mtp"]["accepted"])
            result["sha256"] = hashlib.sha256(json.dumps(data["choices"], sort_keys=True).encode()).hexdigest()
            result["label"] = label
            print(json.dumps(result), flush=True)
            with (args.output / "runs.jsonl").open("a") as f:
                print(json.dumps(result),file=f)
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["control", "candidate", "model", "output"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--candidate-defaults", action="store_true",
                        help="Use the same production flags on both sides, no experimental switches")
    args = parser.parse_args()
    trial(args, "pilot", args.control, [], True)
    for pair in range(5):
        for kind in ("AB" if pair % 2 == 0 else "BA"):
            b = kind == "B"
            trial(args, f"{pair+1}{kind}", args.candidate if b else args.control,
                  ["--skew-experts", "--gpu-top20"] if b and not args.candidate_defaults else [])
