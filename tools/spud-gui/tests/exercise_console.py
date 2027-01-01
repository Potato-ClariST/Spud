"""Exercise a real console-managed server. Requires Test-Desktop.ps1 and model weights."""
import argparse
import http.client
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor


def exercise(port, key):
    def request(path, body=None, token=key):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=150)
        started = time.monotonic()
        try:
            connection.request("GET" if body is None else "POST", path,
                               None if body is None else json.dumps(body),
                               {"Authorization": "Bearer " + token, "Content-Type": "application/json"})
            response = connection.getresponse()
            if response.status != (200 if token else 401):
                raise RuntimeError(response.status, json.load(response))
            if not body or not body.get("stream"):
                return json.load(response)
            # Accept only a real token and a clean end. The initial empty
            # assistant role and SSE keepalives can arrive with a stuck GPU.
            first = None
            for line in response:
                if time.monotonic() - started > 150:
                    raise TimeoutError("No completed stream within 150 seconds")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if first is None:
                        raise RuntimeError("Empty completion")
                    return first
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"])
                for choice in event["choices"]:
                    delta = choice.get("delta", {})
                    if first is None and (delta.get("content") or delta.get("reasoning_content")):
                        first = time.monotonic() - started
            raise RuntimeError("Stream ended before [DONE]")
        finally:
            connection.close()

    def complete(n):
        text = ("Identify the three most common features and explain them. " +
                "The workshop includes maps, paper, ink, tiles, brushes, a notebook, and a blue bicycle. " *
                (20 + 25 * n))
        result = request("/v1/chat/completions", dict(model="spud", temperature=0, max_tokens=80,
                                                       messages=[dict(role="user", content=text)]))
        usage = result["usage"]
        print(usage, flush=True)
        return usage

    request("/v1/models", token="")
    print(request("/v1/models"), flush=True)
    elapsed = request("/v1/chat/completions", dict(
        model="spud", stream=True, temperature=0, max_tokens=32,
        messages=[dict(role="user", content="Say hello in one word.")]))
    print(f"First streamed token in {elapsed:.3f} s", flush=True)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(complete, 1)
        time.sleep(.2)
        second = pool.submit(complete, 2)
        time.sleep(.3)
        print(request("/health"), flush=True)
        first.result()
        second.result()
    for n in (0, 3, 2, 1, 0, 3, 2, 1, 0, 3, 3):
        usage = complete(n)
    assert usage["prompt_tokens_details"]["cached_tokens"] > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", required=True, type=Path, help="Directory with all three release executables")
    parser.add_argument("--model", required=True, type=Path, help="Cache-capable model with sibling companions")
    parser.add_argument("--tray", action="store_true", help="Run requests with the window closed, reconnect and stop from the tray")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3] / "target"
    local = Path(tempfile.mkdtemp(prefix="api-test-", dir=root))
    print(local, flush=True)
    key = secrets.token_hex(32)
    env = dict(os.environ, LOCALAPPDATA=str(local), SPUD_TEST_MODEL=str(args.model.resolve(strict=True)),
               SPUD_TEST_SECRET=key)
    cmd = [root / "gui-tests/desktop/Smoke.exe", local, args.gui.resolve(strict=True)]
    endpoint = local / "endpoint.txt"
    commands = ["start", "ready", "wait", "screens", "zh", "stop"]
    if args.tray:
        commands = ["start", "ready", "tray", "wait", "reopen", "ready", "tray", "tray-stop"]
    proc = subprocess.Popen(cmd + commands, env=env)
    try:
        start = time.monotonic()
        marker = local / "tray.txt" if args.tray else endpoint
        while not marker.exists() or not marker.stat().st_size:
            if proc.poll() is not None or time.monotonic() - start > 245:
                raise RuntimeError("Server did not start")
            time.sleep(.3)
        exercise(int(endpoint.read_text().split(":")[-1].split("/")[0]), key)
    finally:
        (local / "capture").touch()
        if proc.wait(timeout=60):
            raise RuntimeError("Console checks failed")
    print("Authenticated streaming and JSON requests, prompt reuse and shutdown passed.")


if __name__ == "__main__":
    main()
