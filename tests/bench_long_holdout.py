"""Cold non-Rust validation at a confirmed cumulative 10% performance gain.

Use the same positive --round for all builds/models in a comparison. Advance
the round only for the next group of changes. Never use the results to tune.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import subprocess

from bench_spud_long import measure, startup, check_mode
from muse.serve import command, open_worker, require

MINIMUM = 64 * 1024
COUNT = 12


def archive(round_id):
    """Rotate the archive, query, targets, offsets and distractors independently of the engine."""
    require(round_id >= 1, "round numbers start at one")
    rng = random.Random(f"spud-holdout-v1-{round_id}")
    names = "Priya Jules Ada Amir Luca Jun Nina Amal Marta Mei Anika Oscar Ruth Ben Ida Drew".split()
    towns = "Norwood Benton Linden Chester Kenton Barlow Dale Morley Rye Harton Millport Lea".split()
    if round_id % 2:
        domain, action = "rail maintenance", "ESCALATED"
        items = ["a loose platform sign", "a jammed turnstile", "a broken ticket machine",
                 "poor drainage near the main entrance", "a delayed departure board"]
        steps = ["the spare part was fitted", "the location was inspected", "a repair was booked",
                 "the next shift agreed to verify the change", "a technician was called"]
        order = ["ticket", "town", "owner", "voucher"]
    else:
        domain, action = "library acquisitions", "RESERVED"
        items = ["a children's atlas", "a local history collection", "an exhibition catalogue",
                 "a donation of rare books", "an out-of-print reference volume"]
        steps = ["a price was agreed", "the edition was confirmed", "a condition report was filed",
                 "a replacement copy was requested", "the catalogue record was updated"]
        order = ["town", "voucher", "ticket", "owner"]
    rule = (f"For each {action} entry in the {domain} archive, print " + ", ".join(order)
            + " in that field order, separated by commas. Keep the original entry order. "
            "Return exactly twelve lines of plain CSV without headings, commentary or code fences.")
    records, expected = [], []
    # Exactly one selected item in each twelfth of the document.
    span = 105
    picks = {i * span + rng.randrange(12, span - 12) for i in range(COUNT)}
    for i in range(span * COUNT):
        fields = dict(ticket=f"T{10000+i}", town=rng.choice(towns), owner=rng.choice(names),
                      voucher=str(rng.randrange(100000, 1000000)))
        status = rng.choice(["OPEN", "CLOSED", "PENDING", "REVIEWED", "ARCHIVED"])
        if i in picks:
            status = action
            expected.append(",".join(fields[k] for k in order))
        note = rng.choice([
            "At the morning meeting the coordinator noted {item}. By noon {step}.",
            "The evening team followed up on {item} from an earlier visit. They reported that {step}.",
            "After a call about {item}, {step}. The report was passed on at the next handover.",
            "A regional supervisor raised a question about {item}. The notes confirm that {step}.",
        ]).format(item=rng.choice(items), step=rng.choice(steps))
        records.append(f"Ticket {fields['ticket']} from {fields['town']} ({status}). "
                       f"{note} The owner is {fields['owner']}. Voucher {fields['voucher']} "
                       f"was registered at {rng.randrange(8, 20):02d}:{rng.randrange(60):02d} "
                       f"for the review of file {rng.randrange(1000, 10000)}.\n")
    return rule + "\n\n" + "\n".join(records) + "\n" + rule, expected


def grade(answer, expected):
    # Report retrieval separately from strict order, duplicates and extra lines.
    lines = [",".join(c.strip() for c in row.split(",")) for row in answer.strip().splitlines()]
    return dict(exact=lines == expected, hits=len(set(lines).intersection(expected)), total=len(expected))


def request(text, limit):
    return dict(model="spud", temperature=0, seed=42, reasoning_effort="low", max_tokens=limit,
                stream=True, stream_options=dict(include_usage=True, include_timings=True, live_timings=True),
                messages=[dict(role="user", content=text)])


def prepare(cli, model, saved, round_id):
    text, expected = archive(round_id)
    body = request(text, 4096)
    raw = subprocess.check_output([cli, "chat-tokens", "--model", model],
                                  input=json.dumps(body).encode())
    prompt = len(json.loads(raw)["tokens"])
    require(MINIMUM < prompt <= saved["settings"]["ctx"] - body["max_tokens"], "invalid prompt size")
    return body, expected, prompt


def preload_flags(rows, resume=False, stream=False):
    require(not stream or rows is not None, "stream staging needs a preload profile")
    # These options belong to serve only. Optimize still has to report
    # the same applied profile with the same draft, KV and sampling.
    if rows is None:
        return []
    return ["--expert-history", "--preload-experts", "--preload-parallel",
            "--preload-decode-rows", str(rows)] + (["--preload-resume"] if resume else []) + (
            ["--preload-stream"] if stream else [])


def run(cli, model, family, out, round_id, environment, flags, *, preload_rows=None, resume_tile=False, preload_stream=False):
    # Read only. Never start a search or refit a profile using this input.
    flags = ["--environment", environment, *flags]
    saved = json.loads(subprocess.check_output([cli, "optimize", "--model", model, *flags, "--show"]))
    require(saved["profile_status"] == "applied" and saved["settings"]["ctx"] == 262144, "need saved profile")
    prepared = prepare(cli, model, saved, round_id)
    cmd = command(str(cli), str(model), *flags, *preload_flags(preload_rows, resume_tile, preload_stream))
    with open_worker(cmd, out, keep_profiles=True) as worker:
        startup(worker, family, saved)
        warm, _ = measure(worker, family, request("Return only the number four.", 128))
        return run_live(cli, model, family, out, round_id, worker, saved, warm, prepared)


def run_live(cli, model, family, out, round_id, worker, saved, warm, prepared):
    body, expected, prompt = prepared
    print(out, "round", round_id, "input", prompt, flush=True)
    result, answer = measure(worker, family, body)
    m = result["worker"]
    check_mode(m, family, saved["speculation"], saved)
    require(m["prompt"] == prompt, "tokenizer or truncation")
    score = grade(answer, expected)
    result.update(model=model.name, round=round_id, score=score, profile_key=saved["profile_key"],
                  settings=saved["settings"], exe_sha256=sha256(cli.read_bytes()).hexdigest(),
                  warm_generated=warm["worker"]["generated"], expected=expected, answer=answer)
    (out / "holdout.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(out, m["prompt"], m["generated"], m["speculation"], result["finish"],
          round(result["timings"]["prefill_tps"], 2), round(m["ttft_s"], 3),
          round(result["timings"]["decode_tps"], 2), score, flush=True)
    require(result["finish"] == "stop" and score["exact"], "incomplete or inaccurate answer")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cli", "model", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--family", required=True, choices=["Qwen4", "Dense", "NemoChonk"])
    parser.add_argument("--round", required=True, type=int)
    parser.add_argument("--environment", default="default")
    parser.add_argument("--preload-stream", action="store_true")
    parser.add_argument("--resume-tile", action="store_true")
    parser.add_argument("--preload-rows", type=int, help="isolated restart trial only")
    parser.add_argument("flags", nargs=argparse.REMAINDER, help="matching draft and sampling options after --")
    a = parser.parse_args()
    run(a.cli, a.model, a.family, a.out, a.round, a.environment, a.flags[1:] if a.flags[:1] == ["--"] else a.flags,
        preload_rows=a.preload_rows, resume_tile=a.resume_tile, preload_stream=a.preload_stream)
