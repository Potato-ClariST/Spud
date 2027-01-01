"""Export the Spud Rust 70K prompt and run a local llama.cpp HIP comparison."""
import argparse
import hashlib
import json
import secrets
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from check_dynamic_experts import FIXTURE, request


def prompts(cli, pack):
    body = request(FIXTURE)
    warm = dict(body, max_tokens=4096, messages=[dict(role="user", content=(
        "Count from 1 to 100 in ascending order as a single line of numbers separated by a comma and a space. "
        "Output only the numbers and separators."))])
    for name, message, expected in (("warm", warm, 55), ("rust70", body, 69999)):
        raw = subprocess.check_output([cli, "chat-tokens", "--model", pack],
                                      input=json.dumps(message).encode())
        ids = json.loads(raw)["tokens"]
        if len(ids) != expected:
            raise ValueError(f"{name} has {len(ids)} tokens, expected {expected}")
        yield name, message, ids


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    turns = list(prompts(args.cli, args.pack))
    for name, _, ids in turns:
        payload = ",".join(map(str, ids)).encode()
        (args.out / f"{name}.txt").write_bytes(payload)
        print(name, len(ids), hashlib.sha256(payload).hexdigest(), flush=True)
    if args.export_only:
        return
    devices = subprocess.check_output([args.server, "--list-devices"], stderr=subprocess.STDOUT)
    (args.out / "devices.txt").write_bytes(devices)
    if b"9070" not in devices:
        raise RuntimeError("RX 9070 missing. Check HIP dependencies and native GPU access.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    key = secrets.token_hex(24)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    cmd = [str(args.server), "-m", str(args.model), "--ple", str(args.ple),
           "-c", "262144", "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
           "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--moe-cache-fit",
           "--host", "127.0.0.1", "--port", str(port), "-lv", "4"]
    if args.cpu_share is not None:
        cmd += ["--moe-cache-cpu-share", str(args.cpu_share)]
    (args.out / "command.json").write_text(json.dumps(cmd))
    log = args.out / "server.log"
    with log.open("wb") as output, subprocess.Popen(
            cmd + ["--api-key", key], stdout=output, stderr=output) as proc:
        try:
            for _ in range(360):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited. Check {log}")
                try:
                    with urllib.request.urlopen(urllib.request.Request(
                            base + "/health", headers=headers), timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Server startup timed out")
            startup = log.read_text(errors="replace")
            if not all(x in startup for x in ("loaded ROCm backend", "9070", "ROCm0 MoE cache size", "offloaded 42/42")):
                raise RuntimeError(f"Unverified ROCm offload or MoE cache fit. Inspect {log}")
            for name, body, ids in turns:
                data = {k: body[k] for k in ("temperature", "top_k", "top_p", "min_p", "seed")}
                data.update(prompt=ids, n_predict=body["max_tokens"], repeat_penalty=1, cache_prompt=False)
                req = urllib.request.Request(base + "/completion", json.dumps(data).encode(), headers)
                with urllib.request.urlopen(req, timeout=3600) as response:
                    result = json.load(response)
                (args.out / f"{name}.json").write_text(json.dumps(result))
                t = result["timings"]
                print(name, t, result.get("stop_type"), flush=True)
                if t["prompt_n"] != len(ids) or t["cache_n"] or result["stop_type"] != "eos":
                    raise ValueError("Unexpected prompt reuse, length or stop reason")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path("target/release/spud.exe"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--cpu-share", type=float, help="Override the fraction of cache misses computed on CPU")
    for flag in ("server", "model", "ple"):
        parser.add_argument("--" + flag, type=Path)
    options = parser.parse_args()
    if options.cpu_share is not None and not 0 <= options.cpu_share <= 1:
        parser.error("--cpu-share must be between 0 and 1")
    if not options.export_only and not (options.model and options.ple and options.server):
        parser.error("Supply --server, --model and --ple or use --export-only")
    run(options)
