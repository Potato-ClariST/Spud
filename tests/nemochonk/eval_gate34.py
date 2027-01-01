"""Gate 3 & Gate 4 driver for NemoChonk 3-tier serving (quality, >2048 rollback, bench)."""
import argparse
import hashlib
import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "muse"))
import quality as museq  # reuse exact 8-case suite matching Muse


def post_json(port, key, body, timeout=600):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        r = conn.getresponse()
        raw = r.read().decode("utf8", errors="replace")
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {raw[:500]}")
        return json.loads(raw)
    finally:
        conn.close()


def wait_ready(port, key, proc, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"spud serve exited with {proc.returncode}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/health", headers={"Authorization": f"Bearer {key}"})
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError("spud serve did not become ready")


def parse_metrics(log_path: Path):
    items = []
    for line in log_path.read_text(encoding="utf8", errors="replace").splitlines():
        if line.startswith("NemoChonk metrics "):
            items.append(json.loads(line[len("NemoChonk metrics "):]))
    return items


def parse_startup(log_path: Path):
    for line in log_path.read_text(encoding="utf8", errors="replace").splitlines():
        if line.startswith("NemoChonk startup "):
            return json.loads(line[len("NemoChonk startup "):])
    return None


def make_prompt(target_words: int, code: str) -> str:
    filler = "In a distributed runtime engine, buffer ownership stays explicit across tiers. "
    need = max(1, target_words // 11)
    half = need // 2
    parts = [filler] * half + [f"MEMO: The parcel claim code is {code}. "] + [filler] * (need - half)
    return "".join(parts) + "\nWhat is the exact parcel claim code mentioned above? Reply with the code only."


def run_serve_session(args, ctx: int, tasks, log_name: str, extra_env=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    key = secrets.token_hex(16)
    log_path = args.out / log_name
    env = dict(os.environ, SPUD_API_KEY=key)
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(args.cli), "serve",
        "--model", str(args.model),
        "--model-id", "nemochonk",
        "--ctx", str(ctx),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    cmd.extend(args.extra)
    t0 = time.monotonic()
    with log_path.open("wb") as log, subprocess.Popen(cmd, env=env, stdout=log, stderr=log) as proc:
        try:
            wait_ready(port, key, proc, timeout=240)
            results = tasks(port, key)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    startup = parse_startup(log_path)
    metrics = parse_metrics(log_path)
    return {"wall_s": time.monotonic() - t0, "startup": startup, "metrics": metrics, "results": results}


def run_quality_and_rollback(args):
    def tasks(port, key):
        out = []
        # 8-case greedy quality suite matching tests/muse/quality.py (seed 42, low reasoning)
        passed = 0
        items_q = list(museq.tasks())
        for name, prompt, expected in items_q:
            body = {
                "model": "nemochonk",
                "messages": [
                    {"role": "system", "content": "Output plain text only with no markdown fences."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 2048,
                "reasoning_effort": "low",
            }
            resp = post_json(port, key, body)
            ans = (resp["choices"][0]["message"].get("content") or "").strip()
            ok = museq.score(name, ans, expected)
            passed += int(ok)
            out.append({"task": name, "ok": ok, "answer": ans, "expected": expected})
            print(f"  quality[{name}] ok={ok} ans={ans!r}", flush=True)
        # >2048 boundary rollback + cached retry test (cold -> cancel -> cached retry)
        rb_prompt = make_prompt(2800, "DELTA-5519")
        rb_body = {
            "model": "nemochonk",
            "messages": [{"role": "user", "content": rb_prompt}],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 128,
            "reasoning_effort": "low",
        }
        cold = post_json(port, key, rb_body)["choices"][0]["message"].get("content") or ""
        # Send a streaming request and abort mid-way to trigger GDP/KV/IdxK rollback
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        cancel_body = dict(rb_body, stream=True, max_tokens=256)
        conn.request("POST", "/v1/chat/completions", json.dumps(cancel_body).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {key}"
        })
        resp = conn.getresponse()
        _ = resp.read(256)
        conn.close()
        time.sleep(0.5)
        retry = post_json(port, key, rb_body)["choices"][0]["message"].get("content") or ""
        rb_ok = (cold == retry) and ("DELTA-5519" in cold)
        out.append({
            "task": "rollback_gt2048",
            "ok": rb_ok,
            "cold_sha256": hashlib.sha256(cold.encode()).hexdigest(),
            "retry_sha256": hashlib.sha256(retry.encode()).hexdigest(),
            "cold": cold[:120],
        })
        print(f"  rollback_gt2048 ok={rb_ok} cold_sha={hashlib.sha256(cold.encode()).hexdigest()[:16]} retry_sha={hashlib.sha256(retry.encode()).hexdigest()[:16]}", flush=True)
        return {"quality_passed": passed, "quality_total": len(items_q), "items": out}

    res = run_serve_session(args, 16384, tasks, "gate3-quality.log")
    (args.out / "gate3-quality.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf8")
    print(f"Gate 3 summary: {res['results']['quality_passed']}/{res['results']['quality_total']} quality, rollback={res['results']['items'][-1]['ok']}")


def run_bench(args):
    benches = []
    for ctx, words in args.cases:
        def tasks(port, key, words=words, ctx=ctx):
            p = make_prompt(words, "BENCH-9021")
            body = {
                "model": "nemochonk",
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 32,
                "reasoning_effort": "low",
            }
            cold = post_json(port, key, body, timeout=1800)
            retry = post_json(port, key, body)
            return {
                "ctx": ctx,
                "message_sha256": hashlib.sha256(json.dumps(
                    cold["choices"][0]["message"], sort_keys=True
                ).encode()).hexdigest(),
                "cold_usage": cold.get("usage"),
                "retry_usage": retry.get("usage"),
                "match": cold["choices"][0]["message"] == retry["choices"][0]["message"],
            }
        extra = {"SPUD_PROFILE_NEMOCHONK": "1"} if args.profile else None
        tag = f"bench-{ctx}{'-prof' if args.profile else ''}"
        res = run_serve_session(args, ctx, tasks, f"{tag}.log", extra_env=extra)
        benches.append(res)
        (args.out / f"{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf8")
        st = res["startup"]
        ms = res["metrics"]
        if ms:
            c, r = ms[0], ms[-1]
            print(
                f"  ctx={ctx}: load={st['load_s']:.2f}s prompt={c['prompt']} "
                f"cold_pf={c['prefill_tps']:.1f}t/s cold_dec={c['decode_tps']}t/s "
                f"cached={r['cached']} retry_dec={r['decode_tps']}t/s "
                f"map_gb/t={c['decode_mapped_gb_per_tok']:.2f} page_gb/t={c['decode_pageable_gb_per_tok']:.2f} "
                f"min_free={st['peaks']['min_host_free']/1024**3:.2f}GiB match={res['results']['match']}",
                flush=True,
            )
    out_file = "gate4-profile.json" if args.profile else "gate4-bench.json"
    (args.out / out_file).write_text(json.dumps(benches, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["quality", "bench", "profile"], required=True)
    p.add_argument("--contexts", nargs="+", type=int, choices=(2048, 8192, 32768, 65536))
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "quality":
        run_quality_and_rollback(a)
    elif a.mode == "bench":
        a.profile = False
        a.cases = [(2048, 1300), (8192, 6200), (32768, 25000), (65536, 50000)]
        if a.contexts:
            a.cases = [case for case in a.cases if case[0] in a.contexts]
        run_bench(a)
    else:
        a.profile = True
        a.cases = [(8192, 1600)]
        run_bench(a)
