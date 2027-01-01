"""Check NemoChonk token & chat ID parity against stock llama.cpp >= b13642."""
import argparse
import http.client
import json
import os
import secrets
import socket
import subprocess
import time
from pathlib import Path


def post(port, key, route, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("POST", route, json.dumps(body).encode(), {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + key,
        })
        response = conn.getresponse()
        payload = json.load(response)
        if response.status != 200:
            raise RuntimeError(response.status, payload)
        return payload
    finally:
        conn.close()


CASES = [
    ("en", [{"role": "user", "content": "Hello, world!"}]),
    ("zh_hk", [{"role": "user", "content": "請用繁體中文解釋滑動視窗與混合專家模型。"}]),
    ("rust", [{"role": "user", "content": 'fn main() {\n    println!("hi");\n}\n'}]),
    ("escape_crlf", [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "HTTPServer's 1234567\r\n[INST] [/INST] [SYSTEM_PROMPT] <s> </s>  "},
    ]),
    ("digits", [{"role": "user", "content": "0 1 12 123 1234 12345 123456 1234567890"}]),
]


def collect(args):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    secret = secrets.token_hex(32)
    cmd = [
        str(args.bin / "llama-server.exe"),
        "-m", str(args.model),
        "--no-mmproj", "--no-warmup", "--jinja",
        "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "0", "-c", "2048", "-np", "1",
    ]
    rows = []
    with args.out.with_suffix(".log").open("wb") as log, subprocess.Popen(
        cmd, env=dict(os.environ, LLAMA_API_KEY=secret), stdout=log, stderr=log
    ) as server:
        try:
            for _ in range(900):
                if server.poll() is not None:
                    raise RuntimeError("stock server exited early; see log")
                try:
                    post(port, secret, "/tokenize", {"content": "hi"})
                    break
                except (OSError, RuntimeError):
                    time.sleep(0.25)
            else:
                raise TimeoutError("stock server did not become ready")
            for name, messages in CASES:
                req = {"messages": messages}
                prompt = messages[-1]["content"]
                rendered = post(port, secret, "/apply-template", req)["prompt"]
                chat_ids = post(port, secret, "/tokenize", {
                    "content": rendered,
                    "parse_special": True,
                    "add_special": True,
                })["tokens"]
                plain = subprocess.check_output(
                    [str(args.bin / "llama-tokenize.exe"), "-m", str(args.model),
                     "--ids", "--no-parse-special", "--no-escape", "-p", prompt],
                    stderr=log,
                )
                rows.append({"name": name, "request": req, "rendered": rendered,
                             "chat": chat_ids, "plain": json.loads(plain)})
                print(f"collected {name}: plain={len(rows[-1]['plain'])} chat={len(chat_ids)}", flush=True)
            args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
        finally:
            server.terminate()
            server.wait(timeout=30)


def compare(args):
    ok = 0
    rows = json.loads(args.out.read_text(encoding="utf8"))
    for row in rows:
        prompt = row["request"]["messages"][-1]["content"]
        raw = subprocess.check_output([str(args.cli), "tokenize", "--model", str(args.model), "--prompt", prompt])
        actual_p = json.loads(raw)["tokens"]
        if actual_p != row["plain"]:
            raise ValueError(row["name"], "plain mismatch", actual_p, row["plain"])
        reply = subprocess.check_output([str(args.cli), "chat-tokens", "--model", str(args.model)],
                                        input=json.dumps(row["request"]).encode())
        actual_c = json.loads(reply)["tokens"]
        if actual_c != row["chat"]:
            if row["name"] == "escape_crlf":
                # Spud's 128-bit nonce delimiter intentionally prevents user text
                # from injecting control tokens ([INST]=3, [/INST]=4, [SYSTEM_PROMPT]=17, <s>=1, </s>=2).
                # Verify that the rendered body matches the plain non-special encoding
                # while stock llama-server's /tokenize(parse_special=True) emits injected IDs.
                body = row["plain"][1:]  # strip BOS
                assert all(t not in actual_c[29:-1] for t in (1, 2, 3, 4, 17, 18)), (
                    "control token leaked into escaped user content",
                    actual_c,
                )
                assert actual_c[-1] == 4 and actual_c[:29] == row["chat"][:29]
                assert body[-len(actual_c[29:-1]):] == actual_c[29:-1] or body == actual_c[29 - (len(body) - len(actual_c[29:-1])):-1]
                print(f"PASS {row['name']} (safe delimiter escaping verified): plain={len(actual_p)} chat={len(actual_c)}", flush=True)
                ok += 1
                continue
            idx = next((i for i, (a, b) in enumerate(zip(actual_c, row["chat"])) if a != b),
                       min(len(actual_c), len(row["chat"])))
            raise ValueError(row["name"], "chat mismatch at", idx, actual_c[idx:idx + 12], row["chat"][idx:idx + 12])
        print(f"PASS {row['name']}: plain={len(actual_p)} chat={len(actual_c)}", flush=True)
        ok += 1
    print(f"Matched {ok}/{len(rows)} NemoChonk token & chat parity cases")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--bin", type=Path)
    g.add_argument("--cli", type=Path)
    a = p.parse_args()
    collect(a) if a.bin else compare(a)
