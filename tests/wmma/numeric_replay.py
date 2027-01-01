"""Replace structurally invalid numeric windows before trial, preserving the original set."""
import argparse
from pathlib import Path
import random
import secrets

from acceptance import check_files
from independent import LANGUAGES, encode, numeric_block, valid_window
from replay import digest, load, save, sha


def rebuild(root, seed, plan):
    data = root/"data"
    tokens = load(data/"sample.tokens")
    blocks = load(data/"blocks.json")
    if len(tokens) != 130*512 or len(blocks) != 130:
        raise ValueError("unexpected sample size")
    gen = random.Random(seed)
    model = plan["cases"]["base"]["model"]
    changed = []
    old = {b["digest"] for b in blocks}
    for i, row in enumerate(blocks):
        span = slice(i*512, (i+1)*512)
        lang = LANGUAGES[i % 2]
        if row["i"] != i or row["language"] != lang or digest(tokens[span]) != row["digest"]:
            raise ValueError("unmatched original block")
        if valid_window(tokens[span]):
            continue
        piece, new = numeric_block(gen, lang, lambda b: encode(str(root/"spud.exe"), model, b), i)
        if not valid_window(piece) or new["digest"] in old:
            raise ValueError("unexpected replacement")
        changed.append(dict(index=i, original=row["digest"], replacement=new["digest"]))
        tokens[span], blocks[i] = piece, new
    if not changed or len({b["digest"] for b in blocks}) != 130:
        raise ValueError("unexpected replay set")
    return {"sample.tokens": tokens, "blocks.json": blocks, "replaced.json": changed}


def check_replay(root, prepare=False):
    plan = check_files(root)
    data = root/"numeric-r2"
    if prepare:
        data.mkdir()
        save(data/"seed.json", dict(seed=secrets.token_hex(32)))
    fresh = rebuild(root, load(data/"seed.json")["seed"], plan)
    for key, value in fresh.items():
        if prepare:
            save(data/key, value)
        if load(data/key) != value:
            raise ValueError("changed numeric set")
    lock = {key: sha(data/key) for key in [*fresh, "seed.json"]}
    lock["original"] = sha(root/"data-sha.json")
    if prepare:
        save(data/"locked.json", lock)
    if load(data/"locked.json") != lock:
        raise ValueError("changed replay hashes")
    print("numeric replay", fresh["replaced.json"], sha(data/"locked.json"), flush=True)
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--prepare", action="store_true")
    args = ap.parse_args()
    check_replay(args.root.resolve(), args.prepare)
