"""Run a previously sealed local configuration. This module never tunes profiles or writes gate state."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import traceback

from development import grade, streaming
from replay import digest, load, monitor, save, sha, timing
from report import dispatch
from bench_spud_long import check_mode, startup
from muse.serve import open_worker


def check_files(root, data=True):
    if sha(root/"freeze.json").upper() != "02072D2B23799C6B50AC94667673D86950F8B3382A1BD26AFC656E152BBADBE5":
        raise ValueError("different approval")
    for file in ["seal.csv", "artifacts-v1.csv", "frozen-profile-sha.csv", "engine-sources.csv"]:
        with (root/file).open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                path = Path(row["Path"])
                if file == "frozen-profile-sha.csv":
                    path = root/"private"/"Spud"/"profiles"/"v2"/path.name
                if sha(path).lower() != row["Hash"].lower():
                    raise ValueError(f"changed frozen artifact {path.name}")
    if data:
        for name, expected in load(root/"data-sha.json").items():
            if sha(root/"data"/name) != expected:
                raise ValueError("changed independent data")
    plan = load(root/"qa-development.json")
    base, trial = [plan["cases"][arm] for arm in ["base", "verify"]]
    if {k: v for k, v in trial.items() if k != "window_fp8"} != base or trial["window_fp8"] != "verify":
        raise ValueError("unmatched baseline")
    return plan


def stream(worker, item, mode, profile):
    worker.idle()
    times = {}
    def observed(frame):
        count = frame.get("progress", {}).get("generated", 0)
        if count:
            times.setdefault(count, time.perf_counter()-start)

    start_unix = time.time()
    start = time.perf_counter()
    frames = streaming(worker.port, worker.headers["Authorization"].removeprefix("Bearer "),
                       item["body"], on_frame=observed)
    elapsed = time.perf_counter()-start
    m = worker.event("Metrics")
    choices = [c for f in frames for c in f.get("choices", [])]
    finish = choices[-1]["finish_reason"]
    calls = [call for c in choices for call in c["delta"].get("tool_calls", [])]
    channels = ["".join(c["delta"].get(k) or "" for c in choices)
                for k in ("reasoning", "reasoning_content", "content")]
    usage, timings = frames[-1]["usage"], frames[-1]["timings"]
    errors = []
    if not m["cached"] == usage["prompt_tokens_details"]["cached_tokens"] == 0:
        errors.append("cache")
    if not m["generated"] == usage["completion_tokens"] or not item["prompt"] == m["prompt"] == usage["prompt_tokens"]:
        errors.append("token counts")
    if m["ctx"] != 262144 or m["kv_k"] != "q8" or m["kv_v"] != "q8":
        errors.append("context or KV")
    if timings["speculation"] != m["speculation"] or m["greedy"] == item["sample"]:
        errors.append("sampling or speculation")
    if not m.get("tokens_sha256"):
        errors.append("missing token digest")
    try:
        check_mode(m, "Qwen4", mode, profile)
    except (KeyError, ValueError) as exc:
        errors.append(str(exc))
    count = m["generated"]
    if finish == "stop" and count not in times:
        count -= 1
    measured = timing(times, count, elapsed)
    answer = channels[-1]
    if item["category"] == "speed":
        correct = None
        if finish != "length" or count != 256 or not all(k in measured for k in ("p99_ms", "decode_tps", "ttft_s")):
            errors.append("incomplete speed observation")
        if not (m.get("dflash2") or {}).get("proposed"):
            errors.append("missing verification")
    elif item["category"] == "archive":
        correct = (finish == "stop" and not calls and answer.strip().splitlines() == item["expected"]
                   and m["prompt"] > 65536)
    else:
        correct = grade(item["task"], answer, calls, finish, item["expected"])
    # A wrong or incomplete answer remains in the accuracy denominator.
    return dict(task=item["task"], category=item["category"], language=item["language"],
                sample=item["sample"], input_sha256=item["input_sha256"], start_unix=start_unix,
                finish=finish, errors=errors, correct=correct, delivered=count, timing=measured, worker=m,
                usage=usage, reported=timings, channels=channels, calls=calls)


def session(root, out, plan, arm, items):
    for key in list(os.environ):
        if key.startswith("SPUD_"):
            del os.environ[key]
    os.environ["LOCALAPPDATA"] = str(root/"private")
    case = plan["cases"][arm]
    cmd = list(case["cmd"])
    cmd[0] = str(root/"spud-qa.exe")
    profile = None
    if case.get("profile"):
        profile = json.loads(subprocess.check_output([cmd[0], "optimize", *cmd[cmd.index("--model"):], "--show"]))
        frozen = load(root/"profile.json")
        for key in ("settings", "profile_key", "speculation", "ple_digest", "dflash_digest"):
            if profile.get(key) != frozen.get(key):
                raise ValueError(f"changed profile {key}")
        save(out/"profile.json", profile)
    os.environ["SPUD_BENCH_TOKEN_EVENTS"] = "1"
    os.environ["SPUD_BENCH_FP8_WINDOW"] = case.get("window_fp8", "off")
    cmd += case.get("serve_flags", [])
    save(out/"command.json", dict(args=cmd, role=arm, binary_sha256=sha(cmd[0]),
                                  fp8=os.environ["SPUD_BENCH_FP8_WINDOW"], start=time.time()))
    with open_worker(cmd, out/"live", keep_profiles=True) as worker:
        if profile:
            startup(worker, "Qwen4", profile)
        save(out/"startup.json", dict(ready_s=worker.ready))
        with (out/"records.jsonl").open("x", encoding="utf8") as output:
            for i, item in enumerate(items):
                if digest(item["ids"]) != item["input_sha256"]:
                    raise ValueError("input hash mismatch")
                record = stream(worker, item, case["expected_mode"], profile)
                print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
                if i and (i % 100 == 0 or i == len(items)-1):
                    print(out.name, i, "requests", flush=True)
    log = (out/"live"/"worker.log").read_text(encoding="utf8", errors="replace")
    seen = set(re.findall(r"WMMA trial dispatch (draft|verify) ", log))
    if seen != ({"verify"} if arm == "verify" else set()) or (
            arm == "verify" and not dispatch(case, log)["dispatch_confirmed"]):
        raise ValueError("unconfirmed dispatch")
    save(out/"done.json", dict(dispatched=sorted(seen), requests=len(items)-1, finished=time.time(),
                               records_sha256=sha(out/"records.jsonl")))


def suite(group, data):
    if group == "quality":
        yield "plain", "control", [row for row in data if row["plain"]]
        for i, order in enumerate((("base", "verify"), ("verify", "base"))):
            for arm in order:
                yield arm, f"batch{i+1}", data[1000*i:1000*(i+1)]
    elif group == "archive":
        for arm in ("plain", "base", "verify"):
            yield arm, "long", data
    else:
        for i in range(1, 6):
            for arm in (("base", "verify") if i % 2 else ("verify", "base")):
                yield arm, f"pair{i}", data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=("quality", "archive", "speed"))
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    root = args.root.resolve()
    plan = check_files(root)
    def read(name):
        with (root/"data"/(name+".jsonl")).open(encoding="utf8") as src:
            return [json.loads(line) for line in src]
    data = read(args.group)
    warm = read("warm")
    failures = 0
    for arm, label, rows in suite(args.group, data):
        key = f"{args.group}-{label}-{arm}"
        if args.only and key not in args.only:
            continue
        out = root/(args.label+key)
        out.mkdir()
        event = threading.Event()
        mon = threading.Thread(target=monitor, args=(event, Path(plan["telemetry"]), out), daemon=True)
        mon.start()
        try:
            session(root, out, plan, arm, warm+rows)
        except Exception:
            (out/"error.txt").write_text(traceback.format_exc(), encoding="utf8")
            traceback.print_exc()
            failures += 1
        finally:
            event.set()
            mon.join(5)
    if failures:
        raise RuntimeError(f"{failures} incomplete sessions. Keep observations and check error logs.")


if __name__ == "__main__":
    main()
