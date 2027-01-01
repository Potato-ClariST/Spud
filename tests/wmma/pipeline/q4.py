"""Cross-check the unchanged pipeline binary with UD-Q4_K_XL, separate fixed profile."""
import argparse
import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import measure
import report
import series
from replay import load, monitor, prompts, save, sha, spud
from report import write
from shared_results import matched, summarize

ARMS = {"A": "base", "F": "gqa,scan,conv,hc,down"}
ORDERS = ("AF", "FA", "AF", "FA")
ENVIRONMENT = "v35-q4-pipeline-pin"
TASKS = measure.FORMAL
ROUND = 20


def configure(base, arm):
    for key in list(os.environ):
        if key.startswith("SPUD_"):
            del os.environ[key]
    settings = dict(SPUD_PIPELINE=ARMS[arm], SPUD_I8_PREFILL="off")
    os.environ.update(settings, LOCALAPPDATA=str(base/"private"))
    return settings


@contextlib.contextmanager
def sensors(config, dest):
    stop = threading.Event()
    worker = threading.Thread(target=monitor, args=(stop, Path(config["telemetry"]), dest), daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(5)


def checked(base):
    lab = base.parent
    selection = series.verify(lab/"p3")
    for r in series.read(base/"pin-profile.csv"):
        if sha(r["Path"]) != r["Hash"].lower():
            raise ValueError("changed profile")
    if not (base/"pin-done.txt").is_file():
        raise ValueError("missing calibration")
    config = load(lab.parent/"v35.json")
    case = config["cases"]["v35-q4-spud-auto"]
    case["cmd"][0] = str(lab/"p3/spud-pipeline.exe")
    case["cmd"][7] = ENVIRONMENT
    case.update(cli_sha256=sha(config["cli"]), exe_sha256=sha(case["cmd"][0]),
                recorder_sha256=sha(__file__), tasks=list(TASKS), round=ROUND)
    if case["cli_sha256"] != load(lab.parent/measure.BASE/"run.json")["cli_sha256"]:
        raise ValueError("tokenizer changed")
    return config, case, selection


def gate(base, arm, config, case, selection):
    settings = configure(base, arm)
    state = base/("state-"+arm+".json")
    dest = base/("gate-"+arm)
    if dest.exists() or state.exists():
        raise FileExistsError(dest)
    if arm=="F":
        shutil.copyfile(base/"state-A.json", state)
    args = [sys.executable, "-B", "-u", "tests/bench_long_tasks.py", "--engine", "spud", "--family",
            "Qwen4", "--cli", case["cmd"][0], "--model", case["model"], "--gate", str(state),
            "--out", str(dest), "--", "--environment", ENVIRONMENT, "--trust-verified"]
    save(dest.with_suffix(".cmd.json"), dict(cmd=args, env=settings, start=time.time(),
                                             reference=sha(state) if state.exists() else None))
    diag = dest.with_suffix(".diag")
    diag.mkdir()
    with dest.with_suffix(".log").open("xb") as log, sensors(config, diag):
        rc = subprocess.run(args, stdout=log, stderr=log).returncode
    result = load(dest/"gate.json") if (dest/"gate.json").is_file() else {}
    print("gate", arm, rc, result.get("decision"), result.get("gains"), flush=True)
    if rc or result.get("decision") not in ("skip", "advanced"):
        raise ValueError("gate stopped "+arm)
    keys = series.required(ARMS[arm], selection, "gate", ())
    series.check_launches(dest, dict(settings=settings, need_slots=keys))


def initialize(base):
    cfg, case, selection = checked(base)
    hashes = series.read(base/"model-hash.csv")
    if Path(hashes[0]["Path"]) != Path(case["model"]).resolve():
        raise ValueError("Q4 weights changed")
    inputs = {n: dict(body=b, ids=ids) for n, b, ids in prompts(cfg["cli"], case["model"], TASKS, ROUND)}
    previous = load(base.parent.parent/measure.BASE/"inputs.json")
    if any(inputs[name]!=previous[name] for name in TASKS if name!="holdout"):
        raise ValueError("different tokenization")
    dest = base/"speed"
    dest.mkdir()
    save(dest/"requests.json", inputs)
    files = [Path(__file__), Path(measure.__file__), Path(series.__file__), Path(report.__file__),
             Path("tests/wmma/replay.py"), Path("tests/wmma/shared_results.py"), Path("tests/bench_spud_long.py"),
             base/"pin-profile.csv", base/"pin-show.json", base/"model-hash.csv", dest/"requests.json",
             base.parent/"q4-plan.md"]
    save(dest/"plan.json", dict(case=case, arms=ARMS, orders=ORDERS, start=time.time(),
                                hashes={str(f.resolve()):sha(f) for f in files},
                                need=series.required(ARMS["F"], selection, "speed", TASKS)))
    for arm in ARMS:
        gate(base, arm, cfg, case, selection)


def check_dispatch(folder, plan, arm):
    need = plan["need"] if arm=="F" else []
    return series.check_launches(folder, dict(settings={"SPUD_PIPELINE":ARMS[arm]}, need_slots=need))


def observations(folder, plan, arm):
    report.TASKS = TASKS
    info = load(folder/"run.json")
    launches = check_dispatch(folder, plan, arm)
    log = (folder/"live/worker.log").read_text(encoding="utf8", errors="replace")
    if "i8-prefill hit" in log or "fp16-prefill launched" in log:
        raise ValueError("unexpected IQ3 dispatch")
    if sha(folder/"show.json") != sha(folder.parent.parent/"pin-show.json"):
        raise ValueError("profile drift")
    for row in report.collect(folder, None):
        raw = load(folder/(row["task"]+".json"))
        w = raw["worker"]
        if (row["mode"],row["ctx"],row["kv_k"],row["kv_v"],row["tile"],w["threads"],
            row["gpu_experts"],row["cached"]) != ("mtp-2",262144,"q8","q8",4096,8,2112,0):
            raise ValueError("placement drift")
        if row["task"]!="warm" and (not row["decode_tps"] or row.get("verified")!="nonzero counters"):
            raise ValueError("missing delivery or verification evidence")
        stream = w.get("prefill_stream") or {}
        row.update(stage="speed", order=info["order"], round_id=ROUND, profile_id=sha(folder/"show.json"),
                   result_sha256=sha(folder/(row["task"]+".json")), greedy=w.get("greedy"),
                   min_dxgi_margin=w.get("min_dxgi_margin"), peak_commit=w.get("peak_commit"),
                   threads=w["threads"], transfers=stream.get("transfers"), stream_pairs=stream.get("pairs"),
                   pcie_hardware_bytes=None, answer_sha256=raw.get("answer_sha256"),
                   pipeline_session=" ".join(sorted({e["symbol"] for e in launches})),
                   show_s=load(folder/"show-time.json")["elapsed_s"])
        if stream.get("pairs") is not None and w["prompt"]>1:
            row["resident_pair_fraction_est"] = 1 - stream["pairs"]/(320*(w["prompt"]-1))
        yield row


def speed(base):
    config, case, selection = checked(base)
    for arm in ARMS:
        if load(base/f"gate-{arm}/gate.json")["decision"] not in ("skip","advanced"):
            raise ValueError("review gate")
    dest = base/"speed"
    plan = load(dest/"plan.json")
    if plan["case"]!=case or plan["orders"]!=list(ORDERS) or plan["arms"]!=ARMS:
        raise ValueError("comparison changed")
    req = load(dest/"requests.json")
    inputs = [(k,req[k]["body"],req[k]["ids"]) for k in TASKS]
    rows = []
    for pair, order in enumerate(ORDERS, 1):
        for arm in order:
            folder = dest/f"speed-{pair}-{arm}"
            if any(sha(k)!=v for k,v in plan["hashes"].items()):
                raise ValueError("schedule changed")
            settings = configure(base, arm)
            info = dict(case, pair=pair, variant=arm, env=settings, start_unix=time.time(), stage="speed",
                        order=order.replace("F","B"), side="A" if arm=="A" else "B")
            if not (folder/"complete.json").exists():
                folder.mkdir()
                save(folder/"run.json", info)
                save(folder/"inputs.json", req)
                with sensors(config, folder):
                    try:
                        spud(info["cmd"], folder, inputs, info, ROUND)
                    finally:
                        save(folder/"elapsed.json", dict(seconds=time.time()-info["start_unix"]))
            else:
                stamp = load(folder/"complete.json")
                prev = load(folder/"run.json")
                if stamp["plan"]!=sha(dest/"plan.json") or prev!=dict(info,start_unix=prev["start_unix"]):
                    raise ValueError("different session")
            batch = list(observations(folder, plan, arm))
            if tuple(row["task"] for row in batch)!=TASKS or any(
                    row["status"] not in ("recorded","unverified holdout") for row in batch):
                raise ValueError("incomplete measurements")
            if not (folder/"complete.json").exists():
                write(folder/"observations.csv", batch)
                save(folder/"complete.json", dict(done=time.time(),plan=sha(dest/"plan.json")))
            rows.extend(batch)
            print(folder.name, batch[-1]["status"], batch[-1].get("hits"), batch[0]["session_s"], flush=True)
    write(dest/"runs.csv", rows)
    pairs = list(matched(rows))
    index = {(r["pair"], r["task"], r["variant"]): r for r in rows}
    for item in pairs:
        a,b = (index[item["pair"],item["task"],arm] for arm in ("A","F"))
        if (a["start_unix"]<b["start_unix"])!=(item["order"]=="AB"):
            raise ValueError("order changed")
        item.update(variant="F", same_answer=a["answer_sha256"]==b["answer_sha256"],
                    same_mtp=all(a.get(k)==b.get(k) for k in ("proposed","accepted","verified_rows","rounds")))
    write(dest/"pairs.csv", pairs)
    stats = list(summarize(pairs))
    for stat in stats:
        key = stat["metric"]+"_pct"
        x,y = ([p[key] for p in pairs if p["task"]==stat["task"] and p["order"]==order
                and p["status"]=="recorded" and p.get(key) is not None] for order in ("AB","BA"))
        overlap = len(x)==len(y)==2 and min(max(x),max(y))>=max(min(x),min(y))
        stat.update(variant="F", order_overlap=overlap,
                    direction=stat["sign"] if overlap and stat["same_ids"]==4 else "insufficient")
    write(dest/"summary.csv",stats)
    if any(p["status"]!="recorded" for p in pairs):
        raise ValueError("review incomplete or invalid samples")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("action",choices=("initialize","speed"))
    args=ap.parse_args()
    base=args.root.resolve()/"pipeline/q4"
    if args.action=="initialize":
        initialize(base)
    else:
        speed(base)
