"""Dedicated development stream for inspecting Qwen4 sparse positions."""
import argparse
import json
from pathlib import Path
import random
import sys
from measure import prepare, configure, run, check
from replay import encode, holdout, load, save, sha

N = 10*8192+1


def make(root):
    case, _, config = prepare(root, (), 17)
    cli, model = config["cli"], case["model"]

    def encode_any(text):
        b = holdout.request(text, 48)
        ids = encode(cli, model, json.dumps(b), Path(model).stat().st_mtime_ns, Path(cli).stat().st_mtime_ns)
        return b, ids

    rng = random.Random(924770)
    kinds = ("RMS monitor", "channel scanner", "link sampler", "array test", "weather node",
             "storage load", "valve index", "計量站", "燈號", "讀數覆核")
    lines = ["Summarise the following artificial telemetry. Return the last reading in one short sentence.\n"]
    for i in range(4500):
        lines.append(f"{i} {rng.choice(kinds)} on {rng.choice('ABCDEFGH')} read {rng.randrange(100000)} "
                     f"against expected {rng.randrange(100000)}. code={rng.randrange(1000)}\n")
    lo, hi = 0, len(lines)
    while hi-lo>1:
        mid = (hi+lo)//2
        _, ids = encode_any("".join(lines[:mid]))
        if len(ids)>N:
            hi = mid
        else:
            lo = mid
    text = "".join(lines[:lo])
    body, ids = encode_any(text)
    for _ in range(3):
        if len(ids) == N:
            break
        text += " x" * (N-len(ids))
        body, ids = encode_any(text)
    if len(ids) != N:
        raise ValueError(f"cannot form aligned window {len(ids)}")
    dest = root / "pipeline/capture-input.json"
    if dest.exists():
        raise FileExistsError(dest)
    save(dest, dict(body=body, ids=ids, cli=sha(cli), model=model, source=sha(__file__)))
    print("development input", len(ids), sha(dest), flush=True)


def record(root, exe, folder):
    case, requests, config = prepare(root, ("warm",),17)
    data = load(root/"pipeline/capture-input.json")
    if data["cli"] != sha(config["cli"]) or len(data["ids"]) != N or data["model"] != case["model"]:
        raise ValueError("changed development input")
    folder.mkdir(parents=True)
    captures = folder / "tensors"
    captures.mkdir()
    env = dict(check(root), SPUD_PIPELINE="base", SPUD_PIPELINE_CAPTURE=str(captures))
    requests.append(("sparse", data["body"], data["ids"]))
    rows = run(root, folder/"serve", case, requests, config,17,env,exe,"capture",dict(variant="base"))
    files = {p.name: dict(size=p.stat().st_size,sha256=sha(p)) for p in captures.glob("*.bin")}
    save(folder/"files.json", files)
    print(len(files),"tensors",sum(f["size"] for f in files.values()),"bytes")
    if len(files)!=18 or any(r["status"]!="recorded" for r in rows):
        raise ValueError("capture failed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--engine", type=Path)
    p.add_argument("--out", type=Path)
    a=p.parse_args()
    if a.engine:
        record(a.root.resolve(),a.engine.resolve(),a.out.resolve())
    else:
        make(a.root.resolve())
