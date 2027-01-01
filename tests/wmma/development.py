"""Local development only. Grade complete answers and tool requests without executing generated code."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from replay import code_probe_env, digest, holdout, load, save, sha
from bench_spud_long import check_mode, startup
from check_context_limit import streaming
from muse.serve import open_worker
from report import write


def prompts():
    # Even the two sampling modes have different initial text, so they cannot
    # reuse a preceding prompt. The same texts and seed are used in every arm.
    tasks = [
        ("reason-en", "A box has 19 tiles. Set aside 3 and split the rest among four people. "
         "Return just the number per person.", "4"),
        ("reason-hk", "有五張檯，每張有六份餐。客人食咗十一份，再送到三份。淨低幾份？只寫阿拉伯數字。", "22"),
        ("code-en", "What is printed by this Python 3 program? Only output the result.\n"
         "print(sum(i*i for i in range(8) if i%3==1))", "66"),
        ("code-hk", "以下 Python 3 程式會印出咩？只寫結果。\nprint('abcdefg'[::-2])", "geca"),
        ("json-en", 'Return a JSON object with exactly two keys. Use "name" for the string '
         '"water" and "units" for the integer 16. No Markdown.', {"name": "water", "units": 16}),
        ("json-hk", '只輸出 JSON 物件，兩個欄位，id 係字串「0042」，active 係布林值 false。', {"id": "0042", "active": False}),
        ("tool-en", "Call check_stock once for item AX-308. Do not invent a result.", {"sku": "AX-308"}),
        ("tool-hk", "請只調用一次 check_stock，查貨品 HK-190，唔好自行填結果。", {"sku": "HK-190"}),
    ]
    for lang, index in [("en", 104), ("hk", 241)]:
        data = "\n".join(f"rack-{i:03d} tag {107*i+63:06d}" for i in range(327))
        question = (f"Return only the six-digit tag of rack-{index:03d}.\n" if lang == "en"
                    else f"查出 rack-{index:03d} 對應嘅六位數字，只輸出六位數字。\n")
        tasks.append((f"retrieval-{lang}", question + data, f"{107*index+63:06d}"))
    for sample in (False, True):
        for name, text, answer in tasks:
            prefix = ("Case II. " if name.endswith("-en") else "第二題。") if sample else ""
            body = holdout.request(prefix+text, 512)
            if sample:
                body.update(temperature=0.7, top_k=20, top_p=0.9, min_p=0)
            if name.startswith("tool-"):
                body["tools"] = [dict(type="function", function=dict(
                    name="check_stock", description="Look up an item by SKU.",
                    parameters=dict(type="object", required=["sku"], properties={"sku": dict(type="string")})))]
            yield ("sample-" if sample else "greedy-")+name, body, answer


def same_object(text, expected):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError("duplicate field")
        return dict(pairs)
    try:
        value = json.loads(text, object_pairs_hook=unique)
        return (isinstance(value, dict) and value == expected
                and all(type(value[k]) is type(v) for k, v in expected.items()))
    except (TypeError, ValueError):
        return False


def grade(name, text, calls, finish, expected):
    if "-tool-" in name:
        if finish != "tool_calls" or not calls or any(c.get("index") != 0 for c in calls):
            return False
        functions = [x.get("function", {}) for x in calls]
        return ([x["name"] for x in functions if x.get("name")] == ["check_stock"]
                and same_object("".join(x.get("arguments", "") for x in functions), expected))
    if finish != "stop" or calls:
        return False
    return same_object(text, expected) if isinstance(expected, dict) else text.strip() == expected


def encode(cli, model, body):
    payload = {k: body[k] for k in ("messages", "tools", "reasoning_effort") if k in body}
    raw = subprocess.check_output([cli, "chat-tokens", "--model", model], input=json.dumps(payload).encode())
    return json.loads(raw)["tokens"]


def evaluate(port, headers, body):
    frames = streaming(port, headers["Authorization"].removeprefix("Bearer "), body)
    parts = [choice for f in frames for choice in f.get("choices", [])]
    calls = [call for part in parts for call in part["delta"].get("tool_calls", [])]
    channels = ["".join(c["delta"].get(k) or "" for c in parts)
                for k in ("reasoning", "reasoning_content", "content")]
    return dict(finish=parts[-1]["finish_reason"], calls=calls, channels=channels,
                usage=frames[-1]["usage"], timings=frames[-1]["timings"])


def run(root, arm, case, inputs):
    out = root/arm
    out.mkdir()
    cmd = case["cmd"]
    saved = None
    for key in list(os.environ):
        if key.startswith("SPUD_"):
            del os.environ[key]
    if case["profile"]:
        show = [cmd[0], "optimize", *cmd[cmd.index("--model"):], "--show"]
        saved = json.loads(subprocess.check_output(show))
        save(out/"profile.json", saved)
    if "window_fp8" in case:
        os.environ["SPUD_BENCH_FP8_WINDOW"] = case["window_fp8"]
    code_probe_env(cmd, case)
    os.environ["SPUD_BENCH_TOKEN_EVENTS"] = "1"
    cmd = cmd + case.get("serve_flags", [])
    save(out/"settings.json", dict(command=cmd, exe=sha(cmd[0]), window=case.get("window_fp8"),
                                   code_probe=case.get("code_probe")))
    with open_worker(cmd, out/"live", keep_profiles=True) as worker:
        if saved:
            startup(worker, "Qwen4", saved)
        for name, body, expected, ids in inputs:
            worker.idle()
            start = time.time()
            r = evaluate(worker.port, worker.headers, body)
            m = worker.event("Metrics")
            valid = (m["cached"] == 0 and m["prompt"] == len(ids) == r["usage"]["prompt_tokens"]
                     and m["generated"] == r["usage"]["completion_tokens"] and m["ctx"] == 262144
                     and m["kv_k"] == m["kv_v"] == "q8")
            try:
                check_mode(m, "Qwen4", case["expected_mode"], saved)
            except (KeyError, ValueError) as err:
                r["mode_error"] = str(err)
                valid = False
            ok = grade(name, r["channels"][-1], r["calls"], r["finish"], expected)
            h = hashlib.sha256(json.dumps([r["channels"], [x.get("function") for x in r["calls"]]]).encode()).hexdigest()
            row = dict(arm=arm, task=name, valid=valid, correct=ok, finish=r["finish"],
                       mode=m["speculation"], input_sha256=digest(ids), channels_sha256=h,
                       tokens_sha256=m.get("tokens_sha256"),
                       prompt=m["prompt"], cached=m["cached"], generated=m["generated"],
                       proposed=(m.get("dflash2") or {}).get("proposed"),
                       accepted=(m.get("dflash2") or {}).get("accepted"))
            save(out/(name+".json"), dict(start_unix=start, row=row, worker=m, response=r))
            print(arm, name, r["finish"], valid, ok, flush=True)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--label", default="tasks-dev")
    args = parser.parse_args()
    plan = load(args.manifest)
    parent = args.manifest.resolve().parent
    root = parent/args.label
    root.mkdir()
    os.environ["LOCALAPPDATA"] = str(parent/"private")
    cases = plan["cases"]
    models = {c["model"] for c in cases.values()}
    if len(models) != 1:
        raise ValueError("one target per development suite")
    model, = models
    inputs = [(name, body, expected, encode(plan["cli"], model, body)) for name, body, expected in prompts()]
    save(root/"inputs.json", inputs)
    rows = []
    for name, case in cases.items():
        rows.extend(run(root, name, case, inputs))
        write(root/"results.csv", rows)
    print(Counter((r["arm"], r["valid"], r["correct"]) for r in rows))


if __name__ == "__main__":
    main()
