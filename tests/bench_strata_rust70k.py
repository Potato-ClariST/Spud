"""Shared Strata --serve replay using Spud chat IDs, with a Rust 70K entry point."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time

from check_dynamic_experts import FIXTURE, request
from muse.serve import require


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def tokens(cli, model, body):
    data = {key: body[key] for key in ("messages", "reasoning_effort")}
    raw = subprocess.check_output([cli, "chat-tokens", "--model", model],
                                  input=json.dumps(data).encode())
    return json.loads(raw)["tokens"]


def replay(process, ids, limit, log, *, keep_ids=False):
    line = f"GEN {limit} temperature=0.7 top_p=0.9 top_k=20 seed=42 " + ",".join(map(str, ids))
    stamps, out = [], []
    start = time.perf_counter()
    process.stdin.write(line + "\n")
    process.stdin.flush()
    for line in process.stdout:
        elapsed = time.perf_counter() - start
        fields = line.split()
        if line.startswith("T "):
            out.append(int(fields[1]))
            stamps.append(elapsed)
            continue
        print(line.rstrip(), file=log, flush=True)
        require(not line.startswith("ERR"), line)
        if line.startswith("DONE "):
            require(len(out) == int(fields[1]) and len(ids) == int(fields[2]), line)
            complete = fields[5] == "stop" or (keep_ids and fields[5] == "length" and len(out) == limit)
            require(len(out) > 1 and complete and int(fields[8]) == 0, line)
            p95 = sorted(b - a for a, b in zip(stamps, stamps[1:]))[(95*(len(out)-1)-1)//100]
            result = dict(prompt=len(ids), generated=len(out), input_sha256=digest(ids),
                          tokens_sha256=digest(out), finish=fields[5], cached=int(fields[8]),
                          prefill_tps=len(ids)*1000/float(fields[3]), ttft_s=stamps[0],
                          decode_tps=(len(out)-1)*1000/float(fields[4]),
                          client_decode_tps=(len(out)-1)/(stamps[-1]-stamps[0]),
                          p95_ms=p95*1000, client_s=elapsed, done=line.strip())
            if keep_ids:
                result.update(ids=out, output_limit=limit)
            return result
    raise RuntimeError("engine ended before DONE")


def evict_single_prefix(process, first, log):
    # Glimmer retains the last chat header. Replace its single slot with an
    # unrelated token so both the warm-up and measured IDs stay unchanged.
    process.stdin.write(f"GEN 1 temperature=0 {int(first == 0)}\n")
    process.stdin.flush()
    for line in process.stdout:
        print(line.rstrip(), file=log, flush=True)
        require(not line.startswith("ERR"), line)
        if line.startswith("DONE "):
            require(int(line.split()[2]) == 1, line)
            return
    raise RuntimeError("engine ended during prefix eviction")


def run(folder, cmd, prompts, *, keep_ids=False):
    folder.mkdir(parents=True)
    (folder / "command.json").write_text(json.dumps(list(map(str, cmd))), encoding="utf8")
    with (folder / "worker.log").open("wb") as err, (folder / "protocol.log").open("w") as log:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, text=True, encoding="utf8", errors="replace")
        try:
            for line in proc.stdout:
                print(line.rstrip(), file=log, flush=True)
                require(not line.startswith("ERR"), line)
                if line.startswith("READY "):
                    require(line.split()[1] == "262144", "wrong context")
                    break
            else:
                raise RuntimeError("engine did not become ready")
            for name, ids, limit in prompts:
                if name != "warm" and "glimmer" in Path(cmd[0]).name:
                    evict_single_prefix(proc, ids[0], log)
                r = replay(proc, ids, limit, log, keep_ids=keep_ids)
                (folder / (name + ".json")).write_text(json.dumps(r, indent=2), encoding="utf8")
                print(folder, name, r["prompt"], r["generated"], r["prefill_tps"],
                      r["decode_tps"], r["client_s"], flush=True)
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(30)
                except (subprocess.TimeoutExpired, BrokenPipeError):
                    proc.terminate()
                    proc.wait()
            proc.stdout.close()
            proc.stdin.close()


def prompts(cli, model):
    body = request(FIXTURE)
    warm = dict(body, messages=[dict(role="user", content=(
        "Count from 1 to 100 in ascending order as a single line of numbers separated by a comma and a space. "
        "Output only the numbers and separators."))])
    return [("warm", tokens(cli, model, warm), 4096), ("rust", tokens(cli, model, body), 32768)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["cli", "model", "out"]:
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("engine", nargs=argparse.REMAINDER, help="-- <engine> --serve ...")
    a = p.parse_args()
    run(a.out, a.engine[1:] if a.engine[:1] == ["--"] else a.engine, prompts(a.cli, a.model))
