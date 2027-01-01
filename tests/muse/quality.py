"""Matched, greedy answer checks. Never execute generated programs."""
import argparse
import ast
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import time

from serve import Worker, command, open_worker, request, require


def tasks():
    yield "arithmetic", "Compute 137 times 29 minus 58. Reply only with the integer.", "3915"
    yield "hk", ("金鐘站有三班車，分別於08:18、08:32、08:51開出。我08:21到站，需要五分鐘行到月台。"
                 "我最早可以搭邊一班？只用24小時制 HH:MM 回答。"), "08:32"
    yield "rust", ("What does this Rust expression return? Answer just the integer.\n"
                   "(1_i32..=12).filter(|x| x % 3 != 0).map(|x| x * x).sum::<i32>()"), "380"
    yield "code", ("Write a Python expression for the ceiling of n divided by 8 for a nonnegative integer n. "
                   "Use arithmetic operators and integer literals only. No function calls. "
                   "Output just the expression without markdown."), None
    yield "format", ('Return only a JSON object with keys "colour" and "count". '
                     'The box contains three blue marbles and two red marbles. '
                     'Use the more frequent colour in lowercase and its integer count.'), '{"colour":"blue","count":3}'
    archive = "\n".join(f"Line {n:04d}: bin {n%97:02d} contains {(n*17)%413} envelopes." for n in range(410))
    yield "unicode", ("嚴格按原文抽取雙引號內嘅繁體中文，唔好加標點或解釋。備註「已取消」，目的地\"鰂魚涌\"。"), "鰂魚涌"
    yield "negative", ("Which input produces a division by zero in Python: 0, 1, 2, or 3? "
                       "Expression: 24 // (n * n - 4). Reply only with n."), "2"
    yield "retrieval", ("The dispatch label is ORCHID-7294. The following unrelated entries are inventory.\n"
                        + archive + "\nWhat was the dispatch label? Reply with that label alone."), "ORCHID-7294"


def check_code(src):
    # Interpret only a small arithmetic AST, with no eval, imports or calls.
    tree = ast.parse(src, mode="eval")
    if len(list(ast.walk(tree))) > 32:
        return False
    def expression(node, n):
        if isinstance(node, ast.Name) and node.id == "n":
            return n
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 256:
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -expression(node.operand, n)
        if isinstance(node, ast.BinOp):
            a, b = expression(node.left, n), expression(node.right, n)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.FloorDiv):
                return a // b
            if isinstance(node.op, ast.RShift) and 0 <= b <= 16:
                return a >> b
        raise ValueError("not in arithmetic subset")
    return all(expression(tree.body, n) == (n + 7)//8 for n in [*range(129), 1000001, 2**48])


def score(name, content, expected):
    value = content.strip()
    try:
        if name == "code":
            return check_code(value)
        if name == "format":
            return json.loads(value) == json.loads(expected)
        return value == expected
    except (SyntaxError, ValueError, ArithmeticError, RecursionError):
        return False


@contextmanager
def stock(args, directory):
    directory.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    path = directory/"stock.log"
    cmd = [args.stock, "-m", args.model, "--no-mmproj", "--no-warmup", "-ngl", "99", "--jinja",
           "--host", "127.0.0.1", "--port", str(port), "-c", str(args.context), "-np", "1",
           "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "--reasoning-effort", "low"]
    if args.no_thinking:
        cmd[-2:] = ["--reasoning", "off"]
    with path.open("wb") as log, subprocess.Popen(cmd, env=dict(os.environ, LLAMA_API_KEY=key,
            PATH=str(args.stock.resolve().parent)+";"+os.environ["PATH"]), stdout=log, stderr=log) as proc:
        try:
            w = Worker(port, key, path, 0)
            for _ in range(800):
                if proc.poll() is not None:
                    raise RuntimeError(path.read_text(encoding="utf8", errors="replace")[-512:])
                try:
                    w.http("/health")
                    break
                except (OSError, ValueError):
                    time.sleep(.2)
            else:
                raise TimeoutError("stock startup")
            yield w
        finally:
            proc.terminate()
            proc.wait(timeout=30)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["cli", "model", "stock", "out"]:
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--tile", type=int)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--plain-output", action="store_true")
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--case", action="append", choices=[k for k, *_ in tasks()])
    ap.add_argument("--only", choices=["stock", "quantized"])
    args = ap.parse_args()
    results = {}
    variants = [args.only] if args.only else ["stock", "quantized"]
    for variant in variants:
        directory = args.out / variant
        manager = stock(args, directory) if variant == "stock" else open_worker(
            command(args.cli, args.model, "--ctx", str(args.context),
                    *(["--prefill-chunk", str(args.tile)] if args.tile else [])), directory)
        results[variant] = {}
        with manager as worker:
            for name, text, expected in tasks():
                if args.case and name not in args.case:
                    continue
                if args.skip_long and name == "retrieval":
                    continue
                body = dict(request(text, limit=args.max_tokens), reasoning_effort="low")
                if args.plain_output:
                    body["messages"].insert(0, dict(role="system", content=(
                        "Return only the requested answer. No Markdown fences, labels, or commentary. "
                        "Preserve the requested language and exact format.")))
                if args.no_thinking:
                    body.pop("reasoning_effort")
                    body["chat_template_kwargs"] = {"enable_thinking": False}
                if variant == "stock":
                    body["model"] = "spud"
                reply = worker.http("/v1/chat/completions", body)
                choice = reply["choices"][0]
                answer = choice["message"].get("content") or ""
                usage = reply["usage"]
                row = dict(pass_exact=score(name, answer, expected) and choice["finish_reason"] == "stop",
                           prompt_tokens=usage["prompt_tokens"], generated=usage["completion_tokens"],
                           finish=choice["finish_reason"], sha256=hashlib.sha256(answer.encode()).hexdigest())
                (directory/(name+".txt")).write_text(answer, encoding="utf8")
                if variant != "stock":
                    row["metrics"] = worker.event("Dense metrics")
                results[variant][name] = row
                print(variant, name, row["pass_exact"], row["prompt_tokens"], row["generated"], row["finish"], flush=True)
                (args.out/"quality.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    if len(variants) > 1:
        for name in results[variants[0]]:
            require(len({v[name]["prompt_tokens"] for v in results.values()}) == 1, f"different prompt lengths for {name}")


if __name__ == "__main__":
    main()
