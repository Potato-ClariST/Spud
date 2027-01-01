"""Compare raw greedy completions on the same chat IDs, without HTTP or drafts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from quality import ROOT, decoder

sys.path.insert(0, str(ROOT / "tests"))
from check_serve import passed


DATA = json.loads((ROOT / "tools/spud-bench/src/native/fixtures.json").read_text(encoding="utf8"))
LIMITS = dict(intervals=128, summary=256, extraction=256, hk=256, bilingual=768)


def requests():
    for name, limit in LIMITS.items():
        if name in ("intervals", "bilingual"):
            text = DATA["thinking"][name][0] if name == "intervals" else DATA["vocab"][name]
            messages = [{"role": "user", "content": text}]
        else:
            messages = DATA["general"][name]
        yield name, limit, dict(messages=messages, reasoning_effort="off")


def prepare(cli, model, folder):
    lines = []
    for name, limit, request in requests():
        body = json.dumps(request).encode()
        raw = subprocess.check_output([cli, "chat-tokens", "--model", model], input=body)
        prompt = json.loads(raw)
        if prompt["thinking"]:
            raise ValueError("unexpected thinking")
        ids = prompt["tokens"]
        lines.append(f"{name} {limit} {len(ids)} " + " ".join(map(str, ids)) + "\n")
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "cases.txt").write_bytes("".join(lines).encode("ascii"))


def grade(name, text):
    if name == "intervals":
        try:
            rows = json.loads(text)
        except (ValueError, RecursionError):
            return False
        return (rows == DATA["thinking"][name][1]
                and all(type(v) is int for pair in rows for v in pair))
    if name == "bilingual":
        return ("harbour depot" in text.lower() and "海港貨倉" in text
                and len(re.findall("[\\u3400-\\u9fff]", text)) >= 70
                and len(re.findall("[a-z]+", text.lower())) >= 60)
    return passed(name, text)


def check_ids(cases, model, basalt):
    from check_chat import reference
    encoder, tokenizer = reference(basalt, model)
    for (name, limit, request), line in zip(requests(), cases, strict=True):
        ids = []
        for part in encoder.encode(**request, add_generation_prompt=True):
            ids.extend(tokenizer.encode(part.text, allowed_special="all") if part.allow_special
                       else tokenizer.encode_ordinary(part.text))
        if line.split() != [name, str(limit), str(len(ids)), *map(str, ids)]:
            raise ValueError(f"independent prompt encoding differs for {name}")


def report(folder, model, basalt=None, compact=False):
    data = (folder / "cases.txt").read_bytes()
    cases = data.decode("ascii").splitlines()
    if basalt:
        check_ids(cases, model, basalt)
    decode = decoder(model)
    results = {}
    stock_ids = {}
    for engine in ("stock", "q8-k"):
        path = folder / (engine + ".jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for (name, limit), line, row in zip(LIMITS.items(), cases, rows, strict=True):
            ids = line.split()
            if (ids[:3] != [name, str(limit), str(len(ids) - 3)] or row["name"] != name
                    or row["tokens"] != len(ids) - 3 or row["ctx"] != 262144
                    or not 1 <= len(row["generated"]) <= limit
                    or any(type(i) is not int or not 0 <= i < 248320 for i in row["generated"])
                    or any(i in (248044, 248046) for i in row["generated"][:-1])
                    or (len(row["generated"]) < limit and row["generated"][-1] not in (248044, 248046))):
                raise ValueError(f"invalid {name} case")
            if engine == "stock":
                stock_ids[name] = row["generated"]
                if row["kv_k"] != "q8" or row["kv_v"] != "q8":
                    raise ValueError("incorrect stock cache")
            elif (row["kernels"]["kv_v"] != "q8" or row["kernels"]["fp32_scan"]
                  or row["gpu_experts"] != 3270 or row["prefill_tile"] != 4096):
                raise ValueError("incorrect HIP placement")
            answer = decode(row["generated"]).strip()
            ended = row["generated"][-1] in (248044, 248046)
            result = dict(passed=ended and grade(name, answer), ended=ended)
            if compact:
                result["answer_sha256"] = hashlib.sha256(answer.encode()).hexdigest()
            else:
                result["answer"] = answer
            if name == "bilingual":
                result["han"] = len(re.findall("[\u3400-\u9fff]", answer))
                result["english"] = len(re.findall("[a-z]+", answer.lower()))
            results.setdefault(name, {})[engine] = result
            if engine == "q8-k":
                pairs = zip(stock_ids[name], row["generated"], strict=False)
                first = next((i for i, (a, b) in enumerate(pairs) if a != b), None)
                if first is None and len(stock_ids[name]) != len(row["generated"]):
                    raise ValueError("unequal length without a differing token")
                results[name]["first_different_token"] = first
    return dict(input_sha256=hashlib.sha256(data).hexdigest(),
                basalt_checked=bool(basalt), cases=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--prepare", metavar="CLI", type=Path)
    parser.add_argument("--basalt", type=Path, help="Check stored IDs with the pinned offline encoder")
    parser.add_argument("--compact", action="store_true", help="Hash the decoded text")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.model, args.folder)
    else:
        print(json.dumps(report(args.folder, args.model, args.basalt, args.compact), indent=2))
