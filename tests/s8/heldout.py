"""Additional fixed-ID Rust windows and long Python completions for s8_quality."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from quality import ROOT, calculate, decoder


WINDOWS = ("attention", "lib", "quant")
HASHES = {
    "stock": "224b5d74fa6242af6a18cfebe4ad19835ac2bbd36cb6480eed9f15323b0f9b3d",
    "q8-k": "fb778ccb1ae261a5f71cdc3617fcdf6f4ddc35d3f9d1150916a9fd5b556c82b5",
}
# Prompt tokens, approximate rule depth, function name, multiplier and offset.
RULES = {
    "early": (8160, 0.1, "violet", 17, 31),
    "middle": (32768, 0.5, "copper", 23, 19),
    "late": (32768, 0.9, "larch", 13, 47),
}


def prepare(cli, pack, rules=RULES):
    def encode(text):
        return json.loads(subprocess.check_output(
            [cli.resolve(), "tokenize", "--model", pack, "--prompt", text]))["tokens"]

    cases = {}
    # Original spud-reference windows at offsets 512:769. Source edits must
    # not move the scoring targets. Both historical panel hashes still apply.
    frozen = (ROOT / "tests/fixtures/heldout-rust.txt").read_text(encoding="ascii")
    for name, line in zip(WINDOWS, frozen.splitlines(), strict=True):
        fields = line.split()
        ids = list(map(int, fields[3:]))
        if fields[:3] != [name, "0", "257"] or len(ids) != 257:
            raise ValueError(name)
        cases[name] = (0, ids)

    # Use a file to avoid the Windows argument length limit. The same IDs
    # go to each evaluator, including all line breaks at group boundaries.
    length = max(rule[0] for rule in rules.values())
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "source.py"
        text = "".join(f"def rate_{i}(units):\n    return units * {3+i%37} + {7+i%61}\n\n"
                       for i in range(length // 16))
        path.write_bytes(text.encode("ascii"))
        pool = json.loads(subprocess.check_output(
            [cli.resolve(), "tokenize", "--model", pack, "--prompt-file", path]))["tokens"]
    if len(pool) < length:
        raise ValueError("short source pool")
    decode = decoder(pack)
    ends = {token for token in set(pool) if decode([token]).endswith("\n\n")}
    short, long = encode("#\n"), encode("# note\n")
    if (len(short), len(long)) != (2, 3):
        raise ValueError("padding tokenization changed")

    def section(start, budget):
        # Cut only between complete functions and fill at most one
        # function's worth of space with comments.
        stop = start + budget - 2
        while stop > start and pool[stop - 1] not in ends:
            stop -= 1
        gap = budget - (stop - start)
        if not 2 <= gap <= 32:
            raise ValueError("unexpected function boundary")
        pad = long if gap % 2 else []
        return pool[start:stop] + pad + short * ((gap - len(pad)) // 2), stop

    for name, (length, depth, fn, scale, offset) in rules.items():
        rule = encode(f"# The {fn} tariff charges {scale} per unit plus a flat fee of {offset}.\n")
        query = encode(f"def {fn}_tariff(units):\n"
                       f'    """Compute the {fn} charge according to the tariff rule above."""\n    return')
        before, start = section(0, int(length * depth))
        after, _ = section(start, length - len(before) - len(rule) - len(query))
        prompt = before + rule + after + query
        if len(prompt) != length:
            raise ValueError("unexpected prompt length")
        cases[name] = (32, prompt)
    return cases


def correct(text, scale, offset):
    try:
        tree = ast.parse(text.partition("\n")[0].strip(), mode="eval").body
        for units in (0, 1, 2, 17, 113, 4096):
            if calculate(tree, {"units": units}) != units * scale + offset:
                return False
        return True
    except (SyntaxError, ValueError, KeyError, TypeError, ArithmeticError, RecursionError):
        return False


def report(path, cases, decode):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["name"] for r in rows] != list(cases):
        raise ValueError("incomplete or reordered cases")
    results = {}
    total = 0.
    targets = 0
    for row in rows:
        name = row["name"]
        generate, ids = cases[name]
        if row["tokens"] != len(ids) or not 0 < row["seconds"] < math.inf:
            raise ValueError("wrong input length or time")
        if path.stem == "q8-k" and (row["cpu_activations"] != "q8-k" or row["ctx"] != 262144
                or row["prefill_tile"] != 4096 or row["gpu_experts"] != 3270
                or not row["mapped_decode"] or not row["promoted"]
                or not row["kernels"]["rdna4"] or not row["kernels"]["stream_experts"]):
            raise ValueError("unexpected Spud configuration")
        if not generate:
            loss = row["nll"]
            if row["generated"] or not 0 <= loss < math.inf:
                raise ValueError("invalid loss")
            results[name] = math.exp(loss / (len(ids) - 1))
            total += loss
            targets += len(ids) - 1
        else:
            output = row["generated"]
            if (not 0 < row["ttft"] <= row["seconds"] or not 1 <= len(output) <= generate
                    or any(type(i) is not int or not 0 <= i < 248320 for i in output)
                    or any(i in (248044, 248046) for i in output[:-1])
                    or (len(output) < generate and output[-1] not in (248044, 248046))):
                raise ValueError("incomplete generation")
            results[name] = correct(decode(output), *RULES[name][-2:])
    if targets != 256 * len(WINDOWS):
        raise ValueError("missing Rust targets")
    results["rust_ppl"] = math.exp(total / targets)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("target/release/spud.exe"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    panel = None if args.report else prepare(args.cli, args.pack)
    for engine, name in (("stock", "stock-cases"), ("q8-k", "cases")):
        file = args.out / f"{name}.txt"
        if args.report:
            # Score the exact, hash-pinned input used by both evaluators
            # even when the source files in the checkout have since changed.
            data = file.read_bytes()
        else:
            # Retain the historical 8192-position stock panel. The separate
            # phase_e.py control uses the full 256K allocation.
            subset = {k: (n, ids) for k, (n, ids) in panel.items() if engine != "stock" or len(ids) + n <= 8192}
            data = "".join(f"{k} {n} {len(ids)} " + " ".join(map(str, ids)) + "\n"
                           for k, (n, ids) in subset.items()).encode("ascii")
        if hashlib.sha256(data).hexdigest() != HASHES[engine]:
            raise ValueError("held-out corpus changed")
        print(engine, HASHES[engine])
        if args.report:
            subset = {}
            for line in data.decode("ascii").splitlines():
                key, gen, count, *ids = line.split()
                if len(ids) != int(count):
                    raise ValueError("fixture changed")
                subset[key] = int(gen), list(map(int, ids))
            print(json.dumps(report(args.out / f"{engine}.jsonl", subset, decoder(args.pack))))
        else:
            file.write_bytes(data)
