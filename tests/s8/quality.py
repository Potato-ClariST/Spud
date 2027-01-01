"""Fixed-ID quality panel. Compare outcomes, never cross-mode activation identity."""
import argparse
import ast
import hashlib
import json
import math
import operator
import re
from pathlib import Path
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/s2"))
from fixtures import check_sources

# Evaluate the first generated return expression with an allowlisted interpreter.
# Each case includes negative and boundary inputs. No generated code is executed.
TASKS = {
    "square": ("x", "Return the square of x.", lambda x: x*x),
    "distance": ("a, b", "Return the absolute difference between a and b.", lambda a,b: abs(a-b)),
    "ceil_div": ("a, b", "Round a divided by positive b up to the next integer.", lambda a,b: -(-a//b)),
    "clamp": ("x", "Clamp x to the closed interval from 0 to 10.", lambda x: min(10,max(0,x))),
    "even": ("x", "Return True if x is even and False otherwise.", lambda x: x%2 == 0),
    "midpoint": ("a, b", "Return the arithmetic mean of a and b.", lambda a,b: (a+b)/2),
}
NEEDLES = {"early": "Marigold", "middle": "Juniper"}


def prepare(args):
    check_sources(args.pack, args.decoder, args.table)

    def encode(text):
        return json.loads(subprocess.check_output([
            args.cli.resolve(), "tokenize", "--model", args.pack, "--prompt", text]))["tokens"]

    def read(file):
        return (ROOT / file).read_text(encoding="utf-8-sig")

    cases = {}
    for name, path, start in [
        ("powershell", "tests/fixtures/optimizer-5ada87c.txt", 512),
        ("python", "tests/check_pack.py", 256),
        ("rust", "tests/fixtures/decoder-5ada87c.txt", 512),
        ("prose", "tests/fixtures/prose-5ada87c.txt", 256),
    ]:
        ids = encode(read(path)[:7000])[start:start+257]
        if len(ids) != 257:
            raise ValueError(path)
        cases[name] = (0, ids)
    for name, (params, doc, _) in TASKS.items():
        cases[name] = (16, encode(f'def {name}({params}):\n    """{doc}"""\n    return'))
    script = read("tests/fixtures/optimizer-5ada87c.txt")
    for name, label in NEEDLES.items():
        prompt = (script + "\n" if name == "middle" else "")
        prompt += f"# The project codename is {label}.\n" + script + "\n# The project codename is"
        cases[name] = (6, encode(prompt))
    data = "".join(f"{name} {gen} {len(ids)} " + " ".join(map(str, ids)) + "\n"
                   for name, (gen, ids) in cases.items()).encode("ascii")
    if hashlib.sha256(data).hexdigest() != RECIPE:
        raise ValueError("S8 corpus changed. Use the four source files from 5ada87c.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"cases.txt").write_bytes(data)
    print("recipe", hashlib.sha256(data).hexdigest(), flush=True)


RECIPE = "16b67a0cb25c962182559aad14065090769ab694654bc4858cfefe1309e431c9"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
       ast.Pow: operator.pow, ast.BitAnd: operator.and_, ast.Eq: operator.eq,
       ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
       ast.Gt: operator.gt, ast.GtE: operator.ge}


def calculate(node, bindings):
    def value(child):
        return calculate(child, bindings)

    if isinstance(node, ast.Name):
        return bindings[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
        result = node.value
    elif isinstance(node, ast.UnaryOp):
        result = {ast.USub: operator.neg, ast.UAdd: operator.pos,
                  ast.Not: operator.not_}[type(node.op)](value(node.operand))
    elif isinstance(node, ast.BinOp):
        a, b = value(node.left), value(node.right)
        if isinstance(node.op, ast.Pow) and b not in range(5):
            raise ValueError("unsupported exponent")
        result = OPS[type(node.op)](a, b)
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        result = OPS[type(node.ops[0])](value(node.left), value(node.comparators[0]))
    elif isinstance(node, ast.IfExp):
        result = value(node.body if value(node.test) else node.orelse)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = {"abs": abs, "min": min, "max": max}[node.func.id]
        result = fn(*map(value, node.args))
    else:
        raise ValueError("unsupported expression")
    if not abs(result) <= 1e12:
        raise ValueError("out of range")
    return result


def solved(name, text):
    params, _, target = TASKS[name]
    names = params.split(", ")
    cases = [(i,) for i in (-12, -1, 0, 1, 2, 7, 10, 13)]
    if len(names) == 2:
        denominators = (1, 2, 3, 11) if name == "ceil_div" else (-7, 0, 1, 2, 3, 11)
        cases = [(i, j) for i, in cases for j in denominators]
    try:
        tree = ast.parse(text.partition("\n")[0].strip(), mode="eval").body
        for inputs in cases:
            expected = target(*inputs)
            actual = calculate(tree, dict(zip(names, inputs, strict=True)))
            if isinstance(expected, bool) != isinstance(actual, bool) or actual != expected:
                return False
        return True
    except (SyntaxError, ValueError, KeyError, TypeError, ArithmeticError, RecursionError):
        return False


def decoder(pack):
    with pack.open("rb") as f:
        _, _, _, _, offset, size, digest = struct.unpack("<8sHHIQQ32s", f.read(64))
        f.seek(offset)
        raw = f.read(size)
    if hashlib.sha256(raw).digest() != digest:
        raise ValueError("manifest checksum")
    pieces = json.loads(raw)["tokenizer"]["tokens"]
    escape = iter(range(256, 512))
    alphabet = {chr(b if 33 <= b <= 126 or 161 <= b <= 172 or b >= 174 else next(escape)): b
                for b in range(256)}

    def decode(ids):
        out = bytearray()
        for i in ids:
            if i in (248044, 248046):
                break
            if i < 248044:
                out.extend(alphabet[c] for c in pieces[i])
            else:
                out.extend(pieces[i].encode())
        return out.decode("utf-8", "replace")
    return decode


def summarize(path, cases, decode, mode):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["name"] for r in rows] != list(cases):
        raise ValueError(f"incomplete or reordered panel in {path}")
    ppl, coding, retrieval = {}, {}, {}
    prefill = {}
    nll = seconds = elapsed = first = 0.
    total = outputs = decode_steps = 0
    for row in rows:
        name = row["name"]
        gen, n = cases[name]
        ids = row["generated"]
        if (row["tokens"] != n or not 0 <= row["nll"] < math.inf
                or not 0 <= row["ttft"] <= row["seconds"] < math.inf or row["seconds"] <= 0
                or (mode != "stock" and row["cpu_activations"] != mode)
                or any(not 0 <= i < 248320 for i in ids)
                or (gen and not 0 < row["ttft"] <= row["seconds"])
                or len(ids) > gen or (len(ids) < gen and (not ids or ids[-1] not in (248044, 248046)))):
            raise ValueError(f"invalid result for {name} in {path}")
        if not gen:
            total += n - 1
            nll += row["nll"]
            ppl[name] = math.exp(row["nll"] / (n - 1))
            if row.get("prefill_nll") is not None:
                if not 0 <= row["prefill_nll"] < math.inf:
                    raise ValueError(f"invalid prefill loss for {name} in {path}")
                prefill[name] = row["prefill_nll"]
            continue
        text = decode(ids)
        outputs += len(ids)
        seconds += row["seconds"]
        if name in TASKS:
            coding[name] = solved(name, text)
            elapsed += row["seconds"] - row["ttft"]
            first += row["ttft"]
            decode_steps += len(ids) - 1
        else:
            retrieval[name] = {"found": bool(re.match(r"\s*" + NEEDLES[name] + r"\b", text, re.I)),
                               "ttft": row["ttft"], "prefill_tps": n / row["ttft"]}
    result = dict(perplexity=ppl, scored=total, sum_nll=nll, aggregate=math.exp(nll / total),
                  coding=coding, retrieval=retrieval, coding_mean_ttft=first / len(coding),
                  coding_decode_tps=decode_steps / elapsed, generation_s=seconds,
                  generated=outputs, delivered_tps=outputs / seconds)
    result["peak_working_set"] = max(r["peak_working_set"] for r in rows)
    if prefill:
        if prefill.keys() != ppl.keys():
            raise ValueError(f"incomplete prefill scores in {path}")
        result["prefill_perplexity"] = {k: math.exp(v / (cases[k][1] - 1)) for k, v in prefill.items()}
        result["prefill_aggregate"] = math.exp(sum(prefill.values()) / total)
    if mode != "stock":
        for key in ("peak_dxgi_sampled", "gpu_bytes"):
            result[key] = max(r[key] for r in rows)
    return result


def report(args):
    data = (args.out / "cases.txt").read_bytes()
    if hashlib.sha256(data).hexdigest() != RECIPE:
        raise ValueError("recipe mismatch")
    cases = {}
    for line in data.decode("ascii").splitlines():
        name, gen, n, _ = line.split(maxsplit=3)
        cases[name] = int(gen), int(n)
    decode = decoder(args.pack)
    results = {}
    for mode in ("stock", "fp32", "q8-k"):
        row = summarize(args.out / f"{mode}.jsonl", cases, decode, mode)
        results[mode] = row
        row["relative_ppl_vs_stock"] = row["aggregate"] / results["stock"]["aggregate"] - 1
        if "prefill_aggregate" in row and "prefill_aggregate" in results["stock"]:
            row["relative_prefill_ppl_vs_stock"] = row["prefill_aggregate"] / results["stock"]["prefill_aggregate"] - 1
    output = json.dumps(results, allow_nan=False, indent=2)
    (args.out / "summary.json").write_text(output, encoding="ascii")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("target/release/spud.exe"))
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--out", type=Path, default=Path("benchmark-results/quality"))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args)
    elif args.decoder and args.table:
        prepare(args)
    else:
        parser.error("preparation requires --decoder and --table")
