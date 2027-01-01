"""Collect text-only prompt and stop oracles from the pinned stock binaries."""
import argparse
import json
import http.client
import secrets
import socket
import subprocess
import time
from pathlib import Path


def post(port, key, route, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", route, json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": "Bearer " + key})
        response = conn.getresponse()
        payload = json.load(response)
        if response.status != 200:
            raise RuntimeError(response.status, payload)
        return payload
    finally:
        conn.close()


def collect(args):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    secret = secrets.token_hex(32)
    cmd = [args.bin / "llama-server.exe", "-m", args.model, "--no-mmproj", "--no-warmup",
           "--jinja", "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "-c", "8192", "-np", "1"]
    import os
    rows = []
    texts = ["Hello, world!", "請用繁體中文解釋滑動視窗。", "fn main() {\n    println!(\"hi\");\n}\n",
             "HTTPServer's 1234567\r\n<|start|> <image> <video>  "]
    with args.out.with_suffix(".log").open("wb") as log, subprocess.Popen(
            cmd, env=dict(os.environ, LLAMA_API_KEY=secret), stdout=log, stderr=log) as server:
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError("stock server exited")
                try:
                    post(port, secret, "/tokenize", {"content": "..."})
                    break
                except (OSError, RuntimeError):
                    time.sleep(.2)
            else:
                raise TimeoutError("stock server did not become ready")
            for i, prompt in enumerate(texts):
                req = {"messages": [{"role": "user", "content": prompt}]}
                if i == 3:
                    req["messages"].insert(0, {"role": "system", "content": "Reasoning effort: 8."})
                rendered = post(port, secret, "/apply-template", req)["prompt"]
                tokens = post(port, secret, "/tokenize", dict(content=rendered, parse_special=True,
                                                               add_special=True))["tokens"]
                plain = subprocess.check_output(
                    [args.bin / "llama-tokenize.exe", "-m", args.model, "--ids", "--no-parse-special",
                     "--no-escape", "-p", prompt], stderr=log)
                rows.append(dict(request=req, rendered=rendered, chat=tokens, plain=json.loads(plain)))
                print(i, len(tokens), rows[-1]["plain"], flush=True)
            args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
        finally:
            server.terminate()
            server.wait(timeout=30)


def compare(args):
    for row in json.loads(args.out.read_text(encoding="utf8")):
        prompt = row["request"]["messages"][-1]["content"]
        raw = subprocess.check_output([args.cli, "tokenize", "--model", args.model, "--prompt", prompt])
        actual = json.loads(raw)["tokens"]
        if actual != row["plain"]:
            raise ValueError("plain tokens", actual, row["plain"])
        reply = subprocess.check_output([args.cli, "chat-tokens", "--model", args.model],
                                        input=json.dumps(row["request"]).encode())
        actual = json.loads(reply)["tokens"]
        if actual != row["chat"]:
            index = next((i for i, pair in enumerate(zip(actual, row["chat"])) if pair[0] != pair[1]),
                         min(len(row["chat"]), len(actual)))
            raise ValueError("chat tokens", index, actual[index:index+10], row["chat"][index:index+10])
        print(f"Matched {len(actual)} chat IDs and {len(row['plain'])} plain IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["model", "out"]:
        parser.add_argument("--" + field, type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bin", type=Path)
    group.add_argument("--cli", type=Path)
    args = parser.parse_args()
    collect(args) if args.bin else compare(args)
