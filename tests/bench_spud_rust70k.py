"""Run the normalized Rust 70K task on one fresh local Spud worker.

Pass serve flags after --, including --ctx 262144. Keep samples with
--greedy or --prefill-only separate from normal full-answer measurements.
"""
import argparse
import json
from pathlib import Path

from check_dynamic_experts import FIXTURE, reference, request
from bench_spud_long import measure, startup, check_mode
from muse.serve import command, open_worker, require


def turn(worker, family, body, folder, name):
    result, answer = measure(worker, family, body)
    metrics, timings = result["worker"], result["timings"]
    result["ref"] = reference(result)
    (folder / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(name, metrics["prompt"], metrics["generated"], metrics["speculation"], result["finish"],
          round(timings["prefill_tps"], 2), round(metrics["ttft_s"], 3),
          round(timings["decode_tps"], 2), round(result["client_s"], 3), result["ref"], flush=True)
    if family == "Qwen4":
        require(metrics["prompt"] == (55 if name == "warm" else 69999), "Qwen4 prompt")
    if name == "probe":
        require(metrics["generated"] == 4 and "prefill_costs" in metrics, "missing diagnostic")
    else:
        require(result["finish"] == "stop" and answer.strip(), "incomplete answer")
    return result


def bench(cli, model, family, flags, folder, greedy, mode, *, probe=False, compare=None, profile=None):
    body = request(FIXTURE)
    if greedy:
        body["temperature"] = 0.0
    warm = dict(body, max_tokens=4096, messages=[dict(role="user", content=(
        "Count from 1 to 100 in ascending order as a single line of numbers separated by a comma and a space. "
        "Output only the numbers and separators."))])
    if probe:
        require(family == "Qwen4", "prefill diagnostics require Qwen4")
        flags = [*flags, "--prefill-costs"]
    cmd = command(str(cli), str(model), *flags)
    print(folder, flush=True)
    with open_worker(cmd, folder, keep_profiles=bool(profile)) as worker:
        saved = json.loads(profile.read_text(encoding="utf-8-sig")) if profile else None
        if saved:
            startup(worker, family, saved)
        (folder / "command.json").write_text(json.dumps(cmd), encoding="utf8")
        turn(worker, family, warm, folder, "warm")
        if probe:
            return turn(worker, family, dict(body, max_tokens=4), folder, "probe")
        result = turn(worker, family, body, folder, "rust")
        m = result["worker"]
        check_mode(m, family, mode, saved)
        if compare:
            control = json.loads(compare.read_text(encoding="utf8"))
            for key in ("request_sha256", "channels_sha256", "answer_sha256", "finish", "usage"):
                require(result[key] == control[key], f"{key} differs from control")
            if "tokens_sha256" in control["worker"]:
                require(m["tokens_sha256"] == control["worker"]["tokens_sha256"], "output IDs")
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["cli", "model", "out"]:
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--family", required=True, choices=["Qwen4", "Dense", "NemoChonk"])
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--mode", required=True)
    p.add_argument("--profile", type=Path, help="verify saved optimize --show JSON against the running worker")
    check = p.add_mutually_exclusive_group()
    check.add_argument("--prefill-only", action="store_true")
    check.add_argument("--compare", type=Path, help="control rust.json for the same model and sampling")
    p.add_argument("flags", nargs=argparse.REMAINDER)
    a = p.parse_args()
    bench(a.cli, a.model, a.family, a.flags[1:] if a.flags[:1] == ["--"] else a.flags,
          a.out, a.greedy, a.mode, probe=a.prefill_only, compare=a.compare, profile=a.profile)
