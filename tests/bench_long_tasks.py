"""One auto-configured worker for quick speed checks or 64K+ quality evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import bench_long_holdout as holdout
import speed_gate
from bench_spud_long import check_mode, measure, startup
from bench_strata_rust70k import digest, run as run_strata, tokens
from long_tasks import LIMIT, TASKS, request
import quick_tasks
from muse.serve import command, open_worker, require


def body_for(task, quick, limit):
    if task == "warm":
        return request("warm")
    if quick:
        body = request("warm")
        body["messages"][0]["content"] = quick_tasks.prompt(task)
        body["max_tokens"] = quick_tasks.LIMIT
        return body
    return dict(request(task), max_tokens=limit)


def run(cli, model, family, out, engine, args, tasks=TASKS, output_limit=LIMIT, *, quick=False, gate=None, preload_rows=None, resume_tile=False, preload_stream=False):
    if gate is not None:
        require(engine == "spud" and tuple(tasks) == TASKS, "the speed gate needs all three Spud probes")
        quick = True
    require(1 < output_limit <= 65536, "invalid output limit")
    require(engine in ("spud", "strata"), "unknown engine")
    require(len(tasks) == len(set(tasks)), "duplicate task")
    inputs = []
    bodies = {}
    for task in ("warm", *tasks):
        bodies[task] = body = body_for(task, quick, output_limit)
        ids = tokens(cli, model, body)
        limit = body["max_tokens"]
        if task != "warm":
            valid = 1024 <= len(ids) <= 4096 if quick else 65536 < len(ids) <= 262144 - limit
            require(valid, "invalid prompt size")
        inputs.append((task, ids, limit))
    print(out, [(name, len(ids)) for name, ids, _ in inputs], flush=True)
    if engine == "strata":
        require("--serve" in args, "pass Strata's auto-generated worker command after --")
        run_strata(out, args, inputs, keep_ids=True)
        return
    saved = json.loads(subprocess.check_output([cli, "optimize", "--model", model, *args, "--show"]))
    require(saved["profile_status"] == "applied" and saved["settings"]["ctx"] == 262144, "need saved profile")
    cmd = command(str(cli), str(model), *args, *holdout.preload_flags(preload_rows, resume_tile, preload_stream))
    with open_worker(cmd, out, keep_profiles=True) as worker:
        startup(worker, family, saved)
        (out / "command.json").write_text(json.dumps(cmd), encoding="utf8")
        sha = sha256(cli.read_bytes()).hexdigest()
        ids_by_task = {name: ids for name, ids, _ in inputs}

        def probe(name, filename):
            ids = ids_by_task[name]
            r, answer = measure(worker, family, bodies[name])
            m = r["worker"]
            require(m["prompt"] == len(ids), "tokenizer or truncation")
            if name != "warm":
                check_mode(m, family, saved["speculation"], saved)
            r.update(model=model.name, output_limit=bodies[name]["max_tokens"], input_sha256=digest(ids),
                     profile_key=saved["profile_key"], settings=saved["settings"], exe_sha256=sha, answer=answer)
            (out / filename).write_text(json.dumps(r, indent=2), encoding="utf8")
            print(out, name, m["prompt"], m["generated"], m["speculation"], r["finish"],
                  round(r["timings"]["prefill_tps"], 2), round(m["ttft_s"], 3),
                  round(r["timings"]["decode_tps"], 2), flush=True)
            return r

        rows = {name: probe(name, name + ".json") for name in bodies}
        if gate is not None:
            def repeat(name):
                # A preceding identical request could otherwise hit the prefix cache.
                if name == tasks[-1]:
                    measure(worker, family, bodies["warm"])
                return probe(name, name + "-repeat.json")

            def verify(round_id):
                prepared = holdout.prepare(cli, model, saved, round_id)
                return holdout.run_live(cli, model, family, out, round_id, worker, saved, rows["warm"], prepared)

            speed_gate.evaluate(gate, out, rows, repeat, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["cli", "model", "out"]:
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--family", required=True, choices=["Qwen4", "Dense", "NemoChonk"])
    p.add_argument("--engine", required=True, choices=["spud", "strata"])
    p.add_argument("--gate", type=Path, help="Spud reference JSON for automatic 10%% checks")
    p.add_argument("--quick", action="store_true", help="three short speed probes, no quality scoring")
    p.add_argument("--limit", type=int, default=LIMIT)
    p.add_argument("--task", action="append", choices=TASKS)
    p.add_argument("--preload-stream", action="store_true")
    p.add_argument("--resume-tile", action="store_true")
    p.add_argument("--preload-rows", type=int, help="isolated restart trial only")
    p.add_argument("args", nargs=argparse.REMAINDER, help="-- <Spud profile flags or full Strata command>")
    a = p.parse_args()
    run(a.cli, a.model, a.family, a.out, a.engine, a.args[1:] if a.args[:1] == ["--"] else a.args,
        a.task or TASKS, a.limit, quick=a.quick, gate=a.gate, preload_rows=a.preload_rows, resume_tile=a.resume_tile, preload_stream=a.preload_stream)
