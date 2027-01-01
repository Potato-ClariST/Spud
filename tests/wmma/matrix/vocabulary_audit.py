"""Offline t3-trace only. Compare draft, sampled target and target argmax at matching prefixes."""
import argparse
import collections
import csv
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gate import configure, environment, load, save, sha
from bench_long_tasks import tokens
from bench_spud_long import measure
from muse.serve import open_worker, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "exe", "check", "out"):
        p.add_argument(k, type=lambda path: Path(path).resolve())
    p.add_argument("--arms", nargs="+", default=["adaptive","compose64","full"])
    args = p.parse_args()
    src = load(args.check/"plan.json")
    inputs = load(args.check/"inputs.json")
    _, _, _, _, profile, local = environment(args.root, "iq3")
    require(src["profile"] == sha(profile), "profile mismatch")
    cmd = [str(args.exe), *src["cmd"][1:]]
    args.out.mkdir(parents=True)
    save(args.out/"plan.json", dict(argv=sys.argv, exe=sha(args.exe), cmd=cmd,
         source=sha(args.check/"plan.json"), purpose="audit only, includes extra synchronization"))
    for body, ids in inputs.values():
        require(tokens(cmd[0], cmd[5], body) == ids, "input mismatch")
    rows = []
    for arm in args.arms:
        dest = args.out / arm
        private = dest / "private"
        clone = private / profile.relative_to(local)
        clone.parent.mkdir(parents=True)
        shutil.copyfile(profile, clone)
        configure(dict(SPUD_BENCH_MTP_VOCAB=arm, SPUD_BENCH_MTP_TOP1="1",
                       SPUD_BENCH_TOKEN_EVENTS="1"), private)
        with open_worker(cmd, dest/"worker", keep_profiles=True) as worker:
            for task, (body, ids) in inputs.items():
                data, _ = measure(worker, "Qwen4", body)
                save(dest/(task+".json"), data)
                if task == "warm":
                    continue
                w = data["worker"]
                base = load(args.check/f"1-{arm}"/(task+".json"))["worker"]
                m = w["mtp"]
                require(w["gpu_sampling"] and not w["greedy"] and w["prompt"] == len(ids)
                        and w["tokens_sha256"] == base["tokens_sha256"]
                        and m["accepted"] == base["mtp"]["accepted"] and
                        m["unavailable"] == base["mtp"]["unavailable"], "trace drift")
        log = (dest/"worker/worker.log").read_text(encoding="utf8", errors="replace")
        segments = log.split("\nMetrics ")
        require(len(segments) == len(inputs)+1, "incomplete audit")
        for task, segment in zip(inputs, segments):
            if task == "warm":
                continue
            stats = load(dest/(task+".json"))["worker"]["mtp"]
            counts = [collections.Counter(), collections.Counter()]
            for line in segment.splitlines():
                if line.startswith("Vocab audit "):
                    _, _, slot, category = line.split()
                    counts[int(slot)][category] += 1
            for i, c in enumerate(counts):
                tested = stats["second_tested" if i else "first_proposed"]
                accepted = sum(stats["accepted"][i+1:])
                require(sum(c.values()) == tested and c["accept_best"]+c["accept_other"] == accepted,
                        "missing verdicts or terminal draft, inspect trace")
                row = dict(arm=arm, task=task, slot=i+1, tested=tested, accepted=accepted,
                           absent=stats["unavailable"][i], **{key:c[key] for key in
                           ("accept_best","accept_other","reject_draw","reject_top","reject_other")})
                rows.append(row)
            print(arm, task, dict(counts[0]+counts[1]), flush=True)
        with (args.out/"audit.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
