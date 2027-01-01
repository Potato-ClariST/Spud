"""Exercise both waiting slots during a cold 32K prefill on a real worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import urlopen

from opencode_turns import chat_request, launch


def request(endpoint, text, limit):
    payload = dict(model="spud", messages=[dict(role="user", content=text)],
                   temperature=0, max_tokens=limit, reasoning_effort="off")
    with urlopen(chat_request(endpoint, json.dumps(payload).encode()), timeout=300) as reply:
        return json.load(reply)


def await_state(url, busy, queued):
    until = time.monotonic() + 5
    while time.monotonic() < until:
        with urlopen(url.removesuffix("/v1") + "/health", timeout=3) as response:
            status = json.load(response)
        if (status["busy"], status["queued"], status["queue_size"]) == (busy, queued, 2):
            return
        time.sleep(.02)
    raise TimeoutError(status)


def run(endpoint):
    tasks = [("Reply with the single word Apple.", 8), ("What is 9 plus 8?", 12)]
    controls = [request(endpoint, *task) for task in tasks]
    with ThreadPoolExecutor(max_workers=3) as pool:
        long = pool.submit(request, endpoint, " blue" * 32768 + "\nReply OK.", 4)
        await_state(endpoint, True, 0)
        waiting = []
        for i, task in enumerate(tasks, 1):
            waiting.append(pool.submit(request, endpoint, *task))
            await_state(endpoint, True, i)
        try:
            request(endpoint, *tasks[0])
        except HTTPError as error:
            if error.code != 429 or json.load(error)["error"]["code"] != 429:
                raise
        else:
            raise AssertionError("full queue accepted a third waiter")
        if long.result()["usage"]["prompt_tokens"] < 32768:
            raise AssertionError("short prefill")
        for reply, control in zip(waiting, controls, strict=True):
            if reply.result()["choices"] != control["choices"]:
                raise AssertionError("queued reply differs from isolated control")
    await_state(endpoint, False, 0)
    if request(endpoint, *tasks[-1])["usage"]["prompt_tokens_details"]["cached_tokens"] == 0:
        raise AssertionError("missing final retry prefix")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu-experts", type=int, default=3500)
    parser.add_argument("--trust-verified", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        command = [args.cli, "serve", "--model", args.model, "--host", "127.0.0.1", "--port", "0", "--no-profile",
                   "--ctx", "262144", "--threads", "8", "--prefill-chunk", "2048", "--gpu-mib", "13056",
                   "--gpu-experts", str(args.gpu_experts), "--host-headroom-mib", "2048",
                   "--stream-experts", "--device-routing", "--packed-kv", "--fused-decode",
                   "--elastic-experts", "--mtp-2", "--mtp-adaptive-vocab"]
        if args.trust_verified:
            command.append("--trust-verified")
        with launch(command, log) as endpoint:
            run(endpoint)
        rows = [json.loads(line[8:]) for line in log.read_text().splitlines() if line.startswith("Metrics ")]
    if [r["limit"] for r in rows] != [8, 12, 4, 8, 12, 12] or min(r["queue_s"] for r in rows[3:5]) < 5:
        raise AssertionError("expected two long waits in FIFO order")
    print(json.dumps(dict(binary=hashlib.sha256(args.cli.read_bytes()).hexdigest(),
                          metrics=[{k: r[k] for k in ("prompt", "cached", "limit", "queue_s", "ttft_s",
                                                       "total_s", "ctx", "gpu_experts", "kv_k", "kv_v",
                                                       "min_dxgi_margin", "min_host_free")} for r in rows]), indent=2))


if __name__ == "__main__":
    main()
