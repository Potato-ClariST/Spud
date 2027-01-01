"""Matched single-stream text measurements. Keep prompts and local logs outside git."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from serve import command, open_worker, request, require


def encode(cli, model, text):
    raw = subprocess.check_output([cli, "chat-tokens", "--model", model],
                                  input=json.dumps(request(text)).encode())
    return json.loads(raw)["tokens"]


def fixture(cli, model, ctx):
    prefix = "Here are numbered Rust definitions. Read them before answering.\n"
    end = "\nEnd of archive. Give the integer value of ITEM_0003 in decimal."
    def content(n, pad):
        lines = "".join(f"const ITEM_{i:04}: usize = {i*i};\n" for i in range(n))
        return prefix + lines + " archive" * pad + end
    goal = ctx - 64
    n, pad = goal // 16, 0
    for _ in range(15):
        prompt = content(n, pad)
        ids = encode(cli, model, prompt)
        diff = goal - len(ids)
        if diff == 0:
            return prompt, hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        if abs(diff) > 64:
            n = max(1, int(n * (goal-30) / len(ids)))
            pad = 0
        elif diff + pad < 0:
            n -= 1
        else:
            pad += diff
    raise ValueError("unable to size prompt")


def spud(args, folder, context, prompt):
    cmd = command(args.cli, args.model, "--ctx", str(context), "--no-profile",
                  "--host-headroom-mib", "2048", "--kv-k", "q8", "--kv-v", "q8")
    if args.tile:
        cmd.extend(["--prefill-chunk", str(args.tile)])
    with open_worker(cmd, folder) as worker:
        start = worker.event("Dense startup")
        require(start["quantized"] and start["audit"] and start["weights"]["vram"] > 0 and not (start["weights"]["mapped"] or start["weights"]["pageable"]),
                "full residency required")
        result = dict(tile=start["overhead"].get("tile",128), ready_s=worker.ready, verify_s=worker.event("GGUF verification")["verify_s"],
                      load_s=start["load_s"], gpu_allocated=start["gpu_allocated"],
                      host_reserved=start["host_reserved"], startup=start["peaks"])
        body = request(prompt, limit=32)
        for phase, cached in [("cold", 0), ("retry", context - 65)]:
            measured = worker.ask(body)
            event = worker.event("Dense metrics")
            require(measured["prompt"] == context - 64 and measured["cached"] == cached and
                    measured["generated"] == event["generated"] and measured["generated"] > 1,
                    "incorrect token counts")
            require(event["ctx"] == context and event["cached"] == cached
                    and event["speculation"] == "off" and event["kv_k"] == event["kv_v"] == "q8",
                    "wrong cache or engine mode")
            result[phase] = dict(**event, sha256=measured["sha256"])
            print(phase, context, measured["generated"], event["total_s"], flush=True)
        require(result["cold"]["sha256"] == result["retry"]["sha256"], "cached answer changed")
        return result


def stock(args, folder, ctx, prompt):
    folder.mkdir(parents=True)
    path = folder / "prompt.txt"
    path.write_bytes(prompt.encode())
    cmd = [args.stock, "-m", args.model, "--no-mmproj", "--no-warmup", "-ngl", "99",
           "--jinja", "--single-turn", "-c", str(ctx), "-n", "32", "--temp", "0", "-s", "42",
           "--no-context-shift", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
           "--color", "off", "--perf", "--show-timings", "-f", path]
    start = time.perf_counter()
    with (folder / "stock.log").open("wb") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=log, timeout=7200,
                              env=dict(os.environ, PATH=str(args.stock.resolve().parent) + ";" + os.environ["PATH"]))
    elapsed = time.perf_counter()-start
    text = (folder / "stock.log").read_text(encoding="utf8", errors="replace")
    hit = re.search(r"Prompt:\s*([\d.]+) t/s\s*\|\s*Generation:\s*([\d.]+) t/s", text)
    require(proc.returncode == 0 and hit, "stock did not report both rates: " + text[-420:])
    return dict(process_s=elapsed, prefill_tps=float(hit[1]), decode_tps=float(hit[2]))


def summary(rows):
    groups = {}
    def visit(key, value):
        if isinstance(value, dict):
            for k, v in value.items():
                visit(f"{key}/{k}", v)
        elif isinstance(value, (int, float)):
            groups.setdefault(key, []).append(value)
    for row in rows:
        visit(str(row["context"]), row["measurements"])
    return {k: dict(n=len(v), median=statistics.median(v), low=min(v), high=max(v))
            for k, v in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "model", "out", "stock"):
        parser.add_argument("--"+name, type=Path, required=name != "stock")
    parser.add_argument("--contexts", type=int, nargs="+", default=[2048, 8192, 32768])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tile", type=int, help="Optional explicit prefill chunk for tile sweeps")
    args = parser.parse_args()
    binary = args.stock or args.cli
    version = hashlib.sha256(binary.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ctx in args.contexts:
        text, fingerprint = fixture(args.cli, args.model, ctx)
        for i in range(1, args.runs+1):
            folder = args.out / f"{ctx}-{i}"
            result = folder / "result.json"
            if result.exists():
                row = json.loads(result.read_text(encoding="utf8"))
                require((row["binary"], row["prompt_hash"]) == (version, fingerprint), "mixed trials")
                if args.tile:
                    require(row["measurements"]["tile"] == args.tile, "different prefill tile")
            else:
                print("Starting", binary.name, ctx, i, flush=True)
                require(hashlib.sha256(binary.read_bytes()).hexdigest() == version, "changed executable")
                data = (stock if args.stock else spud)(args, folder, ctx, text)
                row = dict(binary=version, prompt_hash=fingerprint, context=ctx, trial=i, measurements=data)
                result.write_text(json.dumps(row, indent=2), encoding="utf8")
                print("Completed", ctx, i, flush=True)
            rows.append(row)
            report = dict(schema=1, runs=rows, summary=summary(rows))
            (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
