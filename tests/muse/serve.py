"""Loopback-only validation for the dense GGUF service and Qwen4 swaps."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time

MIB = 1 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def command(cli, model, *extra):
    return [cli, "serve", "--port", "0", "--model", model, *extra]


class Worker:
    def __init__(self, port, key, log, ready):
        self.port, self.log, self.ready = port, log, ready
        self.headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

    def http(self, route, body=None, code=200):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10800)
        try:
            connection.request("GET" if body is None else "POST", route,
                               None if body is None else json.dumps(body), self.headers)
            response = connection.getresponse()
            data = json.load(response)
            require(response.status == code, f"status {response.status} instead of {code}: {data.get('error')}")
            return data
        finally:
            connection.close()

    def idle(self):
        for _ in range(2400):
            health = self.http("/health")
            if not health["busy"] and not health["queued"]:
                return
            time.sleep(.1)
        raise TimeoutError("drain")

    def active(self, name):
        models = self.http("/v1/models")["data"]
        require([m["id"] for m in models if m["loaded"]] == [name], "resident selection")

    def event(self, name):
        entries = self.log.read_text(encoding="utf8", errors="replace").splitlines()
        return json.loads(next(line[len(name)+1:] for line in reversed(entries) if line.startswith(name+" ")))

    def ask(self, body, code=200):
        self.idle()
        reply = self.http("/v1/chat/completions", body, code)
        if code != 200:
            return None
        answer = hashlib.sha256(json.dumps(reply["choices"], sort_keys=True).encode()).hexdigest()
        usage = reply["usage"]
        return dict(sha256=answer, prompt=usage["prompt_tokens"],
                    cached=usage["prompt_tokens_details"]["cached_tokens"], generated=usage["completion_tokens"])

    def cancel_after(self, body, at):
        self.idle()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300)
        try:
            request = dict(body, stream=True, stream_options=dict(live_timings=True, include_usage=True))
            conn.request("POST", "/v1/chat/completions", json.dumps(request), self.headers)
            with conn.getresponse() as r:
                require(r.status == 200, r.status)
                for line in r:
                    if line.startswith(b"data: ") and not line.startswith(b"data: [DONE]"):
                        obj = json.loads(line[6:])
                        if obj.get("progress", {}).get("processed", 0) >= at:
                            return
                raise ValueError("stream ended before cancellation")
        finally:
            conn.close()


@contextmanager
def open_worker(cmd, directory, *, keep_profiles=False):
    directory.mkdir(parents=True)
    log = directory / "worker.log"
    token = secrets.token_hex(32)
    env = dict(os.environ, SPUD_API_KEY=token)
    if not keep_profiles:
        env['LOCALAPPDATA'] = str(directory.resolve())
    env.pop("SPUD_DESKTOP_KEY", None)
    start = time.perf_counter()
    with log.open("wb") as stream, subprocess.Popen(cmd, env=env, stderr=stream, stdout=stream,
                                                        creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            for _ in range(6000):
                text = log.read_text(encoding="utf8", errors="replace")
                if proc.poll() is not None:
                    raise ValueError(text[-600:])
                hit = re.search(r"^Serving \S+ on http://127\.0\.0\.1:(\d+)\s*$", text, re.M)
                if hit:
                    yield Worker(int(hit[1]), token, log, time.perf_counter()-start)
                    return
                time.sleep(.1)
            raise TimeoutError("startup")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)


def request(text, model="spud", limit=16):
    return dict(model=model, messages=[dict(role="user", content=text)],
                max_tokens=limit, seed=42, temperature=0)


def placement(args):
    commands = [("full", []), ("limited", ["--gpu-mib", str(args.gpu_mib), "--mapped-mib", "1024"])]
    result = {}
    for kind, extra in commands:
        flags = ["--ctx", "32768", "--host-headroom-mib", "2048", "--no-profile", *extra]
        raw = subprocess.check_output([args.cli, "plan", "--model", args.model, "--json",
                                       "--audit-memory", "--explain", *flags])
        plan = json.loads(raw)
        with open_worker(command(args.cli, args.model, *flags), args.out / kind) as w:
            startup = w.event("Dense startup")
            p = plan["placement"]
            require(plan["audit"]["matches"] and startup["audit"] and p["weights"] == startup["weights"]
                    and p["gpu_required"] == startup["gpu_allocated"] and p["host_required"] == startup["host_reserved"]
                    and p["overhead"] == startup["overhead"], "owner mismatch")
            require(all(p["overhead"][name] == 0 for name in ["ple", "recurrence", "index", "routing"]), "unexpected state")
            require(all(p["weights"].values()) if extra else p["weights"]["vram"] == plan["total_weights"], "tiers")
            body = request("Reply with just the number. What is 7 plus 6?", limit=48)
            cold = w.ask(body)
            retry = w.ask(body)
            require(cold["sha256"] == retry["sha256"] and cold["cached"] == 0
                    and retry["cached"] == cold["prompt"]-1, "prefix drift")
            result[kind] = dict(startup=startup, cold=cold, retry=retry, layers=p["layers"])
            print(kind, json.dumps(cold), json.dumps(retry), flush=True)
    require(result["full"]["cold"] == result["limited"]["cold"], "placement changed output")
    (args.out / "placement.json").write_text(json.dumps(result, indent=2), encoding="utf8")


def mixed(args):
    # Only create new names for the real files. Never write through a hard link.
    args.out.mkdir(parents=True)
    alias = args.out / "target.gguf"
    os.link(args.model, alias)
    try:
        cmd = command(args.cli, args.qwen, "--model-id", "qwen4", "--register", f"muse={alias.resolve()}")
        with open_worker(cmd, args.out / "worker") as w:
            w.active("qwen4")
            q = request("Return the result of 2+2.", "qwen4")
            m = request("請只回答香港嘅英文名稱。", "muse", 32)
            first = w.ask(q)
            print("qwen4", first, flush=True)
            alias.unlink()
            w.ask(m, 503)
            w.active("qwen4")
            with alias.open("xb") as f:
                f.write(b"GGUF")
            w.ask(m, 503)
            w.active("qwen4")
            alias.unlink()
            os.link(args.replacement, alias)
            side = alias.with_suffix(".spudple")
            os.link(args.replacement.with_suffix(".spudple"), side)
            try:
                w.ask(m, 503)
            finally:
                side.unlink()
            w.active("qwen4")
            alias.unlink()
            os.link(args.model, alias)
            cold = w.ask(m)
            w.active("muse")
            retry = w.ask(m)
            require(cold["sha256"] == retry["sha256"] and retry["cached"] == cold["prompt"]-1, "bad hit")
            print("muse", cold, retry, flush=True)
            long = request("Record:" + " sample" * 2210 + "\nReturn one word.", "muse", 12)
            w.cancel_after(long, 2048)
            w.idle()
            w.active("muse")
            require(w.ask(m) == retry, "old prefix changed on cancellation")
            recovered = w.ask(long)
            require(recovered["prompt"] > 2048 and recovered["cached"] == 0, "recovery prompt")
            replay = w.ask(long)
            require(recovered["sha256"] == replay["sha256"] and replay["cached"] == recovered["prompt"]-1, "long hit")
            final = w.ask(q)
            w.active("qwen4")
            require(final == first and first["cached"] == 0, "swap-back output drift")
            result = dict(first=first, muse=cold, cached=retry, recovered=recovered, replay=replay, final=final)
            print(json.dumps(result), flush=True)
            (args.out / "mixed.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    finally:
        alias.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ["model", "cli", "out", "qwen", "replacement"]:
        parser.add_argument("--" + field, type=Path, required=field not in ("qwen", "replacement"))
    parser.add_argument("--gpu-mib", type=int, default=8192)
    args = parser.parse_args()
    if args.qwen:
        require(args.replacement, "another valid model file is required")
        mixed(args)
    else:
        placement(args)
