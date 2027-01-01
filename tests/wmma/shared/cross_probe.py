"""Repeat a failed Nano long block, probing dense dispatch AFTER all timings.

The original launch-set check applies unchanged. A probe is never a sample.
"""
from pathlib import Path
import argparse
import time
import traceback

from cross import LONG, check, execute, load, save, sha, startup, validate, verification

PROBE = "story"
FAILURE = "ValueError: missing group"


def eligibility(lab, plan):
    jobs = [j for j in plan["jobs"] if j["model"] == "nano" and j["stage"] == "long"]
    check([j["side"] for j in jobs] == ["auto", "spud"] and
          all(j["order"] == "AB" and j["tasks"] == LONG for j in jobs), "scope")
    old = Path(plan["data"]["nano"]["old"])
    a, b = (lab/j["label"] for j in jobs)
    check((a/"complete.json").exists() and not (b/"complete.json").exists(), "original status")
    check((b/"error.txt").read_text(encoding="utf8").strip().splitlines()[-1] == FAILURE,
          "failure type")
    ev = load(b/"evidence.json")
    check(ev["requested"] == load(old/"evidence.json")["groups"] and
          ev["missing"] == ["attention"] and ev["groups"] == ["iq", "q8", "reuse", "split"]
          and ev["fallback"] is False, "unexpected dispatch")
    logs = [p/"live/worker.log" for p in (b,old)]
    start = startup(logs[0])
    check(start == startup(logs[1]) and start["vram_experts"] == 2225
          and start["overhead"]["tile"] == 8192, "placement changed")
    check(verification(logs[0])["fingerprint"] == verification(logs[1])["fingerprint"],
          "GGUF changed")
    for task in LONG:
        check((a/(task+".json")).is_file() and (b/(task+".json")).is_file(),
              "missing raw measurement")
    probe_len = len(load(old/"inputs.json")[PROBE]["ids"])
    check(128 < probe_len <= 2048, "ineligible dispatch probe")
    return [dict(j, tasks=[*LONG, PROBE]) for j in jobs]


def manifest(lab, plan):
    return dict(plan=sha(lab/"schedule.json"), jobs=eligibility(lab, plan),
                rule_sha256=sha(__file__), probe=PROBE, limit=1)


def run(root, name):
    lab = root/"shared"/name
    plan = load(lab/"schedule.json")
    validate(plan)
    check("finished replacements" in (lab/"replacement.log").read_text(
        encoding="utf-8-sig").splitlines()[-1], "other series active")
    target = lab/"probe.json"
    check(not target.exists(), "already scheduled")
    record = manifest(lab,plan)
    save(target,record)
    for job in record["jobs"]:
        validate(plan)
        out = lab/(job["label"]+"-probe")
        check(not out.exists(), out)
        try:
            execute(root,lab,plan,job,out)
            # Fail closed even if the extra request ran without the expected prefix.
            times = [load(out/(n+".json")) for n in job["tasks"]]
            check(all(a["start_unix"]+a["wall_s"] <= b["start_unix"]
                      for a,b in zip(times,times[1:])), "probe timing")
            save(out/"complete.json",dict(plan=record["plan"],done=time.time(),
                                         label=job["label"],probe=PROBE))
        except Exception:
            out.mkdir(exist_ok=True)
            (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
            traceback.print_exc()
    print(time.strftime("%X"),"finished post-run probes",len(record["jobs"]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("name")
    a = p.parse_args()
    run(a.root.resolve(),a.name)
