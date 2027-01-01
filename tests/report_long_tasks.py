"""Audit matched inputs and export comparable throughput and final-answer checks."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from bench_strata_rust70k import digest
from grade_long_tasks import grade_code, grade_math, story_checks
from long_tasks import request, TASKS
from muse.serve import require
from quick_tasks import LIMIT
from speed_gate import load


def decode(decoder, model, replies):
    # All tasks share the same reasoning setting and chat template.
    payload = dict(request=request("warm"), replies=replies)
    return json.loads(subprocess.check_output([decoder, model], input=json.dumps(payload).encode()))


def read_pairs(model, spud, strata, decoder=None):
    names = [t for t in TASKS if (spud / f"{t}.json").exists() or (strata / f"{t}.json").exists()]
    require(names, "no measured tasks")
    left, right = [{t: load(folder / f"{t}.json") for t in names} for folder in (spud, strata)]
    native = load(strata / "command.json")
    exe = sha256(Path(native[0]).read_bytes()).hexdigest()
    if "--model" in native:
        require(Path(native[native.index("--model")+1]).resolve() == model.resolve(), "wrong Strata GGUF")
    long = left[names[0]]["worker"]["prompt"] > 65536
    if long:
        require(decoder is not None, "provide the long_answers CPU example with --decoder")
        answers = dict(zip(names, decode(decoder, model, [right[t]["ids"] for t in names]), strict=True))
    for task in names:
        a, b = left[task], right[task]
        m = a["worker"]
        require(a["model"] == model.name and m["cached"] == b["cached"] == 0, "model or cache")
        require(a["input_sha256"] == b["input_sha256"] and m["prompt"] == b["prompt"], "different input")
        require(digest(b["ids"]) == b["tokens_sha256"] and b["generated"] == len(b["ids"]), "Strata IDs")
        require(sha256(a["answer"].encode()).hexdigest() == a["answer_sha256"], "Spud answer")
        require(a["output_limit"] == b["output_limit"], "different limits")
        if long:
            require(m["prompt"] > 65536, "long prompt too short")
        else:
            require(1024 <= m["prompt"] <= 4096 and m["generated"] == b["generated"] == LIMIT, "short window")
        for engine, row, metrics, timing in (("Spud", a, m, a["timings"]), ("Strata", b, b, b)):
            answer = (a["answer"] if engine == "Spud" else answers[task]) if long else None
            check = None
            if long:
                check = {"story": story_checks, "math": grade_math, "code": grade_code}[task](answer)
            yield dict(model=model.name, engine=engine, task=task, prompt=m["prompt"], cached=metrics["cached"],
                       generated=metrics["generated"], limit=a["output_limit"], finish=row["finish"],
                       prefill_tps=timing["prefill_tps"], decode_tps=timing["decode_tps"], ttft_s=metrics["ttft_s"],
                       ttft_source="server" if engine == "Spud" else "local_stdio",
                       client_s=row["client_s"], p95_ms=metrics["p95_ms"], input_sha256=row["input_sha256"],
                       exe_sha256=a["exe_sha256"] if engine == "Spud" else exe,
                       profile_key=a["profile_key"] if engine == "Spud" else "",
                       answer_sha256=sha256(answer.encode()).hexdigest() if long else "",
                       answer_chars=len(answer.strip()) if long else "", checks=json.dumps(check) if long else ""), answer


def export(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=3, action="append", type=Path, metavar=("MODEL", "SPUD", "STRATA"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decoder", type=Path)
    opts = parser.parse_args()
    rows = [row for paths in opts.pair for row, _ in read_pairs(*paths, opts.decoder)]
    export(opts.out, rows)
