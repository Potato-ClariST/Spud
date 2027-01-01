"""Compare warm, uncached Nano generation over Spud SSE and Strata's ncx line protocol."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muse.serve import command, open_worker, require
from nemochonk.inventory import NANO, IQ2, WARM, inventory, turn


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def tokens(args, prompt):
    request = dict(messages=[dict(role="user", content=prompt)], reasoning_effort="low")
    out = subprocess.check_output([args.cli, "chat-tokens", "--model", args.model],
                                  input=json.dumps(request).encode())
    return json.loads(out)["tokens"]


def metrics(prompt, count, prefill, decode, stamps, elapsed, output):
    require(count > 1 and len(stamps) == count, "incomplete per-token stream")
    require(0 < stamps[0] < stamps[-1] <= elapsed, "bad first or last timestamp")
    steps = [b-a for a,b in zip(stamps, stamps[1:])]
    require(prefill > 0 and decode > 0 and min(steps) >= 0, "bad timing")
    early = min(32, count-1)
    require(stamps[early] > stamps[0], "missing initial decode interval")
    return dict(prompt=len(prompt), generated=count, input_sha256=digest(prompt),
                tokens_sha256=output, prefill_s=prefill, prefill_tps=len(prompt)/prefill,
                engine_decode_tps=(count-1)/decode, first_s=stamps[0], last_s=stamps[-1],
                client_decode_tps=(count-1)/(stamps[-1]-stamps[0]), client_s=elapsed,
                early_steps=early, early_tps=early/(stamps[early]-stamps[0]),
                p95_step_ms=1000*sorted(steps)[(95*len(steps)-1)//100],
                max_step_ms=1000*max(steps))


def spud(args, folder, prompts):
    flags = ["--no-profile", "--ctx", "16384", "--prefill-chunk", "4096",
             "--host-headroom-mib", "2048", "--gpu-mib", "12800"]
    mode = "dflash2" if args.dflash2 else "ngram" if args.lookup else "off"
    flags += ["--dflash2", str(args.dflash2)] if args.dflash2 else ["--no-mtp"]
    if mode == "ngram":
        flags.append("--ngram")
    with open_worker(command(str(args.cli), str(args.model), *flags), folder) as worker:
        for key, text, ids, limit in prompts:
            stamps = {}

            def observe(frame, start):
                n = frame.get("progress", {}).get("generated", 0)
                if n:
                    stamps.setdefault(n, time.perf_counter() - start)

            row = turn(worker, "NemoChonk", text, limit, on_frame=observe)
            (folder / f"{key}.json").write_text(json.dumps(row, indent=2), encoding="utf8")
            (folder / f"{key}-times.json").write_text(json.dumps(stamps), encoding="utf8")
            m = row["worker"]
            require(m["prompt"] == len(ids) and m["cached"] == 0 and m["gpu_sampling"], key)
            require(m["speculation"] == mode, "Spud mode")
            if key == "inventory":
                require(set(stamps) == set(range(1,limit+1)), "missing progress, repeat the trial")
                require(m["generated"] == limit, "use a shorter limit for a matched run")
                return metrics(ids, limit, len(ids)/m["prefill_tps"], (limit-1)/m["decode_tps"],
                               [stamps[i] for i in range(1, limit+1)], row["client_s"], m["tokens_sha256"])


def strata(args, folder, prompts):
    folder.mkdir()
    cmd = [args.strata, "--serve", "--model", args.model, "--ctx", "16384", "--kv", "q8_0",
           "--vram-gib", "12.5", "--ram-gib", "48", "--spec", str(int(args.lookup))]
    with (folder / "worker.log").open("wb") as log:
        proc = subprocess.Popen(cmd, stderr=log, stdout=subprocess.PIPE, stdin=subprocess.PIPE,
                                text=True, encoding="utf8", errors="replace")
        try:
            for line in proc.stdout:
                if line.startswith("INFO "):
                    require("arch=nemochonk" in line and "mtp=0" in line, line)
                    (folder / "info.txt").write_text(line, encoding="utf8")
                if line.startswith("READY "):
                    require(line.split()[1] == "16384", "wrong context")
                    break
                require(not line.startswith("ERR"), line)
            else:
                raise RuntimeError("Strata startup failed, see worker.log")
            for key, _, ids, limit in prompts:
                data = f"GEN {limit} temperature=0 top_k=1 seed=42 " + ",".join(map(str, ids))
                output = []
                stamps = []
                t = time.perf_counter()
                proc.stdin.write(data + "\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    elapsed = time.perf_counter() - t
                    require(not line.startswith("ERR"), line)
                    fields = line.split()
                    if line.startswith("T "):
                        output.append(int(fields[1]))
                        stamps.append(elapsed)
                    if line.startswith("DONE "):
                        require(int(fields[1]) == len(output) and int(fields[2]) == len(ids), line)
                        report = dict(done=line.strip(), times=stamps, tokens_sha256=digest(output))
                        (folder / f"{key}.json").write_text(json.dumps(report), encoding="utf8")
                        if key == "inventory":
                            require(len(output) == limit, "use a shorter limit for a matched run")
                            return metrics(ids, limit, float(fields[3])/1000, float(fields[4])/1000,
                                           stamps, elapsed, digest(output))
                        break
                else:
                    raise RuntimeError("Strata ended without DONE")
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(timeout=30)
                except (subprocess.TimeoutExpired, BrokenPipeError):
                    proc.terminate()
                    proc.wait()
            proc.stdout.close()
            proc.stdin.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--strata", type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--engines", choices=["spud", "strata"], nargs="+", default=["spud", "strata"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--lookup", action="store_true")
    parser.add_argument("--dflash2", type=Path,
                        help="Spud-only draft folder. With --lookup, Strata still uses --spec 1.")
    args = parser.parse_args()
    require(args.repeats > 0 and args.limit > 1, "bad test dimensions")
    require(args.strata or "strata" not in args.engines, "supply --strata")
    args.model = args.models / NANO / IQ2
    os.environ.pop("SPUD_NC_CACHE_PERCENT", None)
    os.environ.pop("SPUD_PROFILE_NEMOCHONK", None)
    args.out.mkdir(parents=True)
    prompts = [(key, text, tokens(args, text), n) for key, text, n in
               [("warm", WARM, 64), ("inventory", inventory(), args.limit)]]
    writer = None
    controls = {}
    with (args.out / "results.csv").open("w", newline="", encoding="utf8") as out:
        for i in range(args.repeats):
            for name in args.engines[::(-1 if i % 2 else 1)]:
                print(i+1, name, flush=True)
                fn = spud if name == "spud" else strata
                result = fn(args, args.out / f"{name}-{i+1}", prompts)
                draft = name == "spud" and bool(args.dflash2)
                row = dict(engine=name, lookup=args.lookup and not draft, dflash2=draft, run=i+1, **result)
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
                print(*(f"{k}={v:.3f}" for k, v in row.items() if isinstance(v, float)), flush=True)
                require(controls.setdefault(name, result["tokens_sha256"]) == result["tokens_sha256"],
                        f"{name} output changed between trials")


if __name__ == "__main__":
    main()
