"""Public black-box HTTP probe. No assumptions about internal tokenization or cache layout."""
import argparse
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
import traceback

from replay import load, save, sha


def measure(port, headers, request, out):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=450)
    data = json.dumps(request)
    frames = []
    try:
        start = time.perf_counter()
        con.request("POST", "/v1/chat/completions", data, headers)
        with con.getresponse() as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status} {resp.read(1024)!r}")
            with out.with_suffix(".jsonl").open("x", encoding="utf8") as dst:
                for line in resp:
                    now = time.perf_counter()-start
                    if not line.startswith(b"data:"):
                        continue
                    event = line[5:].strip()
                    if event == b"[DONE]":
                        break
                    obj = json.loads(event)
                    print(json.dumps([now, obj]), file=dst, flush=True)
                    if "error" in obj:
                        raise RuntimeError(obj["error"])
                    frames.append((now, obj))
        wall = time.perf_counter()-start
    finally:
        con.close()
    usage = next((v["usage"] for _, v in reversed(frames) if v.get("usage")), {})
    choices = [(dt, c) for dt, obj in frames for c in obj.get("choices", [])]
    times = [dt for dt, c in choices if any(c.get("delta", {}).get(k)
             for k in ("content", "reasoning", "reasoning_content"))]
    finish = next((c["finish_reason"] for _, c in reversed(choices) if c.get("finish_reason")), None)
    # A content frame can contain several pieces or a partial token. Do not
    # convert the first visible chunk into a per-token timestamp.
    result = dict(usage=usage, wall_s=wall, first_chunk_s=times[0] if times else None,
                  last_chunk_s=times[-1] if times else None, streamed_chunks=len(times), finish=finish,
                  ttft_s=None, decode_tps=None, token_identity="unconfirmed",
                  reported_timings=[v["timings"] for _, v in frames if "timings" in v])
    save(out.with_suffix(".json"), result)
    return result


def probe(case, out, inputs):
    out.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = case["cmd"] + ["--addr", f"127.0.0.1:{port}"]
    secret = secrets.token_hex(24)
    headers = {"Authorization": "Bearer "+secret, "Content-Type": "application/json"}
    env = dict(os.environ, STRATA_API_KEY=secret)
    save(out/"run-public.json", dict(cmd=cmd, sha256=sha(cmd[0]), start_unix=time.time()))
    start = time.perf_counter()
    with (out/"public.log").open("xb") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            while time.perf_counter()-start < 480:
                if proc.poll() is not None:
                    raise RuntimeError(f"startup returned {proc.returncode}")
                con = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    con.request("GET", "/v1/models", headers=headers)
                    with con.getresponse() as resp:
                        if resp.status == 200:
                            models = json.loads(resp.read())["data"]
                            if models:
                                break
                except OSError:
                    pass
                finally:
                    con.close()
                time.sleep(1)
            else:
                raise TimeoutError("waiting for /v1/models")
            save(out/"start.json", dict(ready_s=time.perf_counter()-start, models=models))
            for task in ("warm", "story", "math", "code"):
                body = dict(inputs[task]["body"], model=models[0]["id"], stream_options=dict(include_usage=True))
                save(out/(task+"-request.json"), body)
                row = measure(port, headers, body, out/task)
                print(out.name, task, row["finish"], row["usage"], flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()
    root = args.manifest.resolve().parent
    for name, case in load(args.manifest)["cases"].items():
        folder = root/name
        if folder.exists():
            raise FileExistsError(folder)
        try:
            probe(case, folder, load(root/("original-"+case["variant"])/"inputs.json"))
        except Exception:
            if folder.exists():
                (folder/"error.txt").write_text(traceback.format_exc(), encoding="utf8")
            traceback.print_exc()
