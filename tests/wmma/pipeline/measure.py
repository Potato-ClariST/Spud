"""Paired measurements for the isolated prompt kernels. Run from repository root."""
import argparse
import csv
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report
from replay import load, monitor, prompts, save, sha, spud

BASE = "direct/direct-speed-1-B"
TASKS = ("warm", "dev22", "dev68", "story", "math", "code", "2k", "8k", "rust", "holdout")
FORMAL = tuple(k for k in TASKS if not k.startswith("dev"))
NEED = {"fp_fast_10", "fp_fast_12", "extra_skip_7", "extra_down_skip_4", "extra_down_fast_7", "extra_down_fast_12"}


def check(root):
    for path in (root / "pipeline/inputs.csv", root / "intpref/pin-profile.csv"):
        for rec in csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()):
            if rec["Hash"].lower() != sha(rec["Path"]):
                raise ValueError(f"changed input {rec['Path']}")
    return load(root / "direct/dispatch.json")["arms"]["B"]


def prepare(root, tasks, round_id):
    config = load(root / "v35.json")
    case = load(root / BASE / "run.json")
    if sha(config["cli"]) != case["cli_sha256"] or sha(case["cmd"][0]) != case["exe_sha256"]:
        raise ValueError("reference has changed")
    data = load(root / BASE / "inputs.json")
    if "holdout" in tasks and round_id != 17:
        f = root / "pipeline" / f"request-{round_id}.json"
        if not f.exists():
            [(name, body, ids)] = prompts(config["cli"], case["model"], ["holdout"], round_id)
            if name != "holdout" or len(ids) <= 65536:
                raise ValueError("short holdout")
            save(f, dict(body=body, ids=ids, cli=case["cli_sha256"], model=case["model"]))
        data["holdout"] = load(f)
        if data["holdout"]["cli"] != case["cli_sha256"] or data["holdout"]["model"] != case["model"]:
            raise ValueError("stale ids")
    return case, [(name, data[name]["body"], data[name]["ids"]) for name in tasks], config


def configure(root, settings):
    for key in list(os.environ):
        if key.startswith("SPUD_"):
            del os.environ[key]
    os.environ.update(settings, LOCALAPPDATA=str(root / "private"))


def run(root, out, case, requests, config, round_id, env, exe, stage, job):
    configure(root, env)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "inputs.json", {n: dict(body=b, ids=ids) for n, b, ids in requests})
    start = time.time()
    info = dict(case, cmd=[str(exe), *case["cmd"][1:]], env=env,
                recorder_sha256=sha(__file__), start_unix=start, tasks=[r[0] for r in requests],
                exe_sha256=sha(exe), round=round_id, stage=stage, **job)
    if stage == "costs":
        info["serve_flags"] = ["--prefill-costs"]
    save(out / "run.json", info)
    event = threading.Event()
    mon = threading.Thread(target=monitor, args=(event, Path(config["telemetry"]), out), daemon=True)
    mon.start()
    try:
        spud(info["cmd"], out, requests, info, round_id)
    finally:
        event.set()
        mon.join(5)
        save(out / "elapsed.json", dict(seconds=time.time() - start))
    rows = list(collect(out))
    report.write(out / "observations.csv", rows)
    print(out.name, round(time.time()-start, 2), "s", [(r["task"], round(r["prefill_tps"], 1),
          r["status"]) for r in rows if r["task"] != "warm"], flush=True)
    return rows


def collect(out):
    info = load(out / "run.json")
    report.TASKS = tuple(info["tasks"])
    log = (out / "live/worker.log").read_text(encoding="utf8", errors="replace")
    kernels = set(re.findall(r'fp16-prefill launched "([^"]+)"', log))
    seen = set(re.findall(r'pipeline launched "([^"]+)"', log))
    original_i8 = set(re.findall(r'i8-prefill hit "([^"]+)"', log))
    int8 = info["env"].get("SPUD_I8_PREFILL") == "iq3"
    if int8:
        allowed = {k.replace("input_", "fp_") for k in original_i8}
        dispatch_ok = (NEED - allowed <= kernels <= NEED and
                       original_i8 == {"input_fast_10", "input_fast_12"} and
                       "i8-prefill direct fallback" not in log)
    else:
        dispatch_ok = kernels == NEED and not original_i8
    for row in report.collect(out, None):
        task = row["task"]
        path = out / f"{task}.json"
        raw = load(path)
        m = raw["worker"]
        transfers = m.get("prefill_stream") or {}
        row.update(stage=info["stage"], series_order=info.get("series_order"), round_id=info["round"],
                   profile_id=sha(out/"show.json"), result_sha256=sha(path), greedy=m.get("greedy"),
                   min_dxgi_margin=m.get("min_dxgi_margin"), peak_commit=m.get("peak_commit"),
                   threads=m.get("threads"), transfers=transfers.get("transfers"),
                   stream_pairs=transfers.get("pairs"), pcie_hardware_bytes=None,
                   answer_sha256=raw.get("answer_sha256"), fp16_session=" ".join(sorted(kernels)),
                   pipeline_session=" ".join(sorted(seen)), int8_requested=" ".join(sorted(original_i8)),
                   show_s=load(out/"show-time.json")["elapsed_s"])
        if transfers.get("pairs") is not None and m["prompt"]>1 and not m["cached"]:
            row["resident_pair_fraction_est"] = 1 - transfers["pairs"] / (320*(m["prompt"]-1))
        errors = [] if row["status"] == "recorded" else [row["status"]]
        if (row["mode"],row["ctx"],row["kv_k"],row["kv_v"],row["tile"],row["threads"],
                row["gpu_experts"],row["cached"]) != ("mtp-2",262144,"q8","q8",4096,8,3200,0):
            errors.append("runtime configuration")
        if not dispatch_ok or not set(info.get("require", [])).issubset(seen):
            errors.append("dispatch")
        if task != "warm" and (not row["decode_tps"] or row.get("verified")!="nonzero counters"):
            errors.append("delivery or speculation")
        row["status"] = ", ".join(errors) if errors else "recorded"
        yield row


def drift(root):
    env = check(root)
    case, requests, config = prepare(root, TASKS, 17)
    if env != case["env"]:
        raise ValueError("control has changed")
    out = root / "pipeline/drift"
    rows = run(root, out, case, requests, config, 17, env, case["cmd"][0], "drift", dict(variant="B5"))
    prior = {row["task"]: row for row in report.collect(root/BASE, None)}
    for row in rows:
        prev = prior[row["task"]]
        row["same_ids"] = row["tokens_sha256"] == prev["tokens_sha256"]
        row["vs_prior_pct"] = 100 * (row["prefill_tps"] / prev["prefill_tps"] - 1)
    report.write(out/"drift.csv", rows)
    print([(r["task"],r["same_ids"],round(r["vs_prior_pct"],2)) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["drift"])
    args = parser.parse_args()
    drift(args.root.resolve())
