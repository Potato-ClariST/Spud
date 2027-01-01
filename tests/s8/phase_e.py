"""Recreate and score the matched 256K Q8/Q8 midpoint and Rust panel."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import heldout
import kv_rust
from quality import ROOT, decoder


DIGEST = "51d079eedba7c7296704f93c544502fb66481fb6b6fc8c963a741f1428606f31"
MOVES = "07cfe57fd6b603a8a549306df2ba6e6cc598cf79e1ac69042fe56cd5b612861b"
LONG = "b5541f452746d9fff9d117e833749fc1346579d0c5fcc228bcf25b39d2419578"


def checked(path, digest=DIGEST):
    data = path.read_text(encoding="ascii").encode("ascii")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"wrong input IDs in {path}")


def prepare(cli, model, folder):
    rust = (ROOT / "tests/fixtures/phase-e-rust.txt").read_text(encoding="ascii")
    kv_rust.checked(rust.encode("ascii"))
    cases = heldout.prepare(cli, model, {
        name: (length, depth, "copper", 23, 19) for name, length, depth in
        [("early", 32768, 0.1), ("middle", 32768, 0.5), ("late", 32768, 0.9),
         ("mid128", 131072, 0.5), ("mid256", 262112, 0.5)]
    })
    count, tokens = cases["middle"]
    data = f"middle {count} {len(tokens)} " + " ".join(map(str, tokens)) + "\n" + rust
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "mid.txt"
    path.write_bytes(data.encode("ascii"))
    checked(path)
    moves = "".join(f"{name} 32 32768 " + " ".join(map(str, cases[name][1])) + "\n"
                    for name in ("early", "late"))
    (folder / "moves.txt").write_bytes(moves.encode("ascii"))
    checked(folder / "moves.txt", MOVES)
    longer = "".join(f"{name} 32 {len(cases[name][1])} " + " ".join(map(str, cases[name][1])) + "\n"
                     for name in ("mid128", "mid256"))
    (folder / "long.txt").write_bytes(longer.encode("ascii"))
    checked(folder / "long.txt", LONG)


def attention(path, scores):
    cells = {}
    for line in path.read_text().splitlines():
        if not line.startswith("Rust "):
            continue
        _, name, scan, scalar, nll = line.split()
        key = scan, scalar, name
        if key in cells or not nll.startswith("nll="):
            raise ValueError("unexpected attention result")
        cells[key] = float(nll[4:])
    if len(cells) != 16 or any(not 0 < n < 25600 for n in cells.values()):
        raise ValueError("incomplete or invalid attention panel")
    results = {}
    for mode, scan in [("q8-groups", "scan=true"), ("q8-groups-serial", "scan=false")]:
        for scalar in ("scalar=true", "scalar=false"):
            values = [cells[scan, scalar, name] for name in kv_rust.NAMES]
            if scalar == "scalar=false":
                for name, loss in zip(kv_rust.NAMES, values, strict=True):
                    if not math.isclose(math.exp(loss / 256), scores[mode]["prefill_nll"][name],
                                        rel_tol=1e-10):
                        raise ValueError("repeated attention control changed")
            results[f"{scan} {scalar}"] = math.exp(sum(values) / 1024)
    return results


def check_generation(row, name, length):
    ids = row["generated"]
    if (row["name"] != name or row["tokens"] != length or not 1 <= len(ids) <= 32
            or any(type(i) is not int or not 0 <= i < 248320 for i in ids)
            or any(i in (248044, 248046) for i in ids[:-1])
            or (len(ids) < 32 and ids[-1] not in (248044, 248046))):
        raise ValueError(f"invalid {name} completion")


def report(folder, model, extended=False):
    checked(folder / "mid.txt")
    decode = decoder(model)
    scores = {}
    controls = {}
    for mode in ("stock", "q8-groups", "q8-groups-serial"):
        path = folder / "stock.jsonl"
        if mode != "stock":
            root = folder / mode.replace("q8", "wide")
            checked(root / "cases.txt")
            path = root / "q8-k.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != 5 or any(r["ctx"] != 262144 for r in rows):
            raise ValueError(f"incomplete or incorrect context in {path}")
        first = rows[0]
        check_generation(first, "middle", 32768)
        if mode == "stock":
            if any(r["kv_k"] != "q8" or r["kv_v"] != "q8" for r in rows):
                raise ValueError("stock must use Q8/Q8")
        elif any(first[k] != rows[1][k] for k in
                 ("kernels", "prefill_tile", "gpu_experts", "cpu_activations")):
            raise ValueError("midpoint settings differ from Rust settings")
        text = decode(first["generated"])
        controls[mode] = first
        scores[mode] = dict(answer=text.split("\n")[0], correct=heldout.correct(text, 23, 19),
                            **kv_rust.score(mode, rows[1:]))
    if scores["q8-groups"]["nll"] != scores["q8-groups-serial"]["nll"]:
        raise ValueError("the single-token controls diverged")
    result = dict(input_sha256=DIGEST, targets=1024, results=scores,
                  stock_matches_wmma=controls["stock"]["generated"] == controls["q8-groups"]["generated"])
    if extended:
        result["attention"] = attention(folder / "attention.txt", scores)
        for panel, digest, cases in (
                ("moves", MOVES, [("early", 32768), ("late", 32768)]),
                ("long", LONG, [("mid128", 131072), ("mid256", 262112)])):
            result[panel + "_sha256"] = digest
            for mode in ("q8-groups", "q8-groups-serial"):
                root = folder / (panel + "-" + mode.replace("q8", "wide"))
                checked(root / "cases.txt", digest)
                rows = [json.loads(line) for line in (root / "q8-k.jsonl").read_text().splitlines()]
                for (name, length), row in zip(cases, rows, strict=True):
                    check_generation(row, name, length)
                    if any(row[k] != controls[mode][k] for k in
                           ("ctx", "kernels", "prefill_tile", "gpu_experts", "cpu_activations")):
                        raise ValueError(f"invalid {name} control")
                    text = decode(row["generated"])
                    scores[mode][name] = dict(answer=text.split("\n")[0], correct=heldout.correct(text, 23, 19))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--prepare", metavar="CLI", type=Path)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.model, args.folder)
    else:
        print(json.dumps(report(args.folder, args.model, args.extended), indent=2, allow_nan=False))
