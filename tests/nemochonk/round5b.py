"""Round 5B hot-swap and seeded stochastic smoke, using real HTTP requests."""
import argparse
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess

from eval_gate34 import post_json, wait_ready, parse_metrics


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [str(args.cli), "serve", "--ctx", "8192", "--model-id", "muse",
           "--model", str(args.muse), "--register", f"nemochonk={args.model}",
           "--register", f"qwen={args.qwen}", "--mtp", str(args.mtp),
           "--mtp-depth", str(args.depth), "--port", str(port), "--host", "127.0.0.1"]
    key = secrets.token_hex(16)
    log_path = args.out / "swaps.log"
    turns = []
    with log_path.open("wb") as log, subprocess.Popen(
            cmd, stdout=log, stderr=log, env=dict(os.environ, SPUD_API_KEY=key)) as proc:
        try:
            wait_ready(port, key, proc, timeout=360)
            for i, model in enumerate(["muse", "nemochonk", "qwen", "nemochonk", "muse"]):
                body = {"model": model, "temperature": 0, "seed": 42, "max_tokens": 256,
                        "reasoning_effort": "low", "messages": [{"role": "user",
                        "content": "Compute 17 + 25. Output only the number."}]}
                response = post_json(port, key, body)
                message = response["choices"][0]["message"]
                answer = (message.get("content") or "").strip()
                usage = response["usage"]
                cached = usage["prompt_tokens_details"]["cached_tokens"]
                turns.append({"model": model, "answer": answer, "cached": cached})
                print(turns[-1], flush=True)
                if answer != "42" or cached:
                    raise ValueError(turns[-1])
                if i == 1:
                    body.update(temperature=0.8, top_p=0.9, top_k=40, min_p=0.01,
                                presence_penalty=0.2, frequency_penalty=0.3)
                    outputs = [post_json(port, key, body)["choices"][0]["message"] for _ in range(2)]
                    if outputs[0] != outputs[1] or not outputs[0].get("content"):
                        raise ValueError("empty or nondeterministic seeded retry")
        finally:
            proc.terminate()
            proc.wait(timeout=60)
    metrics = parse_metrics(log_path)
    if len(metrics) != 4 or not all(m["mtp"]["steps"] for m in metrics):
        raise ValueError("missing companion verification")
    (args.out / "swaps.json").write_text(json.dumps({
        "turns": turns, "stochastic_retry": True, "metrics": metrics
    }, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["cli", "model", "mtp", "muse", "qwen", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--depth", type=int, choices=range(1, 5), required=True)
    run(parser.parse_args())
