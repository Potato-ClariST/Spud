"""HTTP capacity and retrieval check on a saved profile or a fixed 256K Q8/Q8 draft pair."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Keep the wire-format check independent of the native client.
from contextlib import contextmanager
import http.client
import os
import re
import secrets
import time


class Rejected(Exception):
    pass


def streaming(port, token, body, *, on_frame=None):
    # Bypass HTTP proxies and redirects. The server binds a private ephemeral loopback port.
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body),
                       {"Content-Type": "application/json", "Authorization": "Bearer " + token})
        response = client.getresponse()
        if response.status != 200:
            raise Rejected(f"HTTP {response.status}")
        frames = []
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                return frames
            frame = json.loads(payload)
            if "error" in frame:
                raise Rejected("Spud reported an inference error")
            if on_frame is not None:
                on_frame(frame)
            frames.append(frame)
        raise Rejected("incomplete stream")
    finally:
        client.close()


@contextmanager
def server(command, log):
    token = secrets.token_hex(24)
    with log.open("wb") as output, subprocess.Popen(
            command, stderr=output, stdout=subprocess.DEVNULL, env=dict(os.environ, SPUD_API_KEY=token)) as worker:
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                messages = log.read_text(encoding="utf8", errors="replace")
                if worker.poll() is not None:
                    if any(s in messages for s in ("live DXGI budget exceeded", "host headroom exhausted",
                                                   "insufficient host memory", "requested plan exceeds GPU",
                                                   "allocating ", "out of memory")):
                        raise Rejected("insufficient live memory at startup")
                    raise ValueError("Spud failed to start. " + messages[-500:].strip())
                ready = re.search(r"^Serving spud on http://127\.0\.0\.1:(\d+)\s*$", messages, re.M)
                if ready:
                    yield int(ready[1]), token
                    return
                time.sleep(.15)
            raise TimeoutError("Spud startup exceeded ten minutes.")
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:
                    worker.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()


def prompt_kernels(settings, rows):
    """The one kind of prompt kernels behind these requests. A worker that logs
    q8_prompt has to name the kernels of each request, and builds before the
    FP16 kernels log neither. Without a log, settings is None."""
    logged = settings is not None and "q8_prompt" in settings
    if logged and type(settings["q8_prompt"]) is not bool:
        raise ValueError("invalid prompt kernels in the kernel settings")
    found = [row.get("prompt_kernels", None if logged else "q8") for row in rows]
    kernels = found[0] if found else None
    if kernels not in ("fp16", "q8") or any(name != kernels for name in found):
        raise ValueError("mixed or unknown prompt kernels")
    if settings is not None and kernels != ("q8" if settings.get("q8_prompt", True) else "fp16"):
        raise ValueError("prompt kernels differ from the kernel settings")
    return kernels


def logged_kernels(lines):
    """prompt_kernels() for all requests in the lines of a worker log."""
    settings, rows = ([json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]
                      for prefix in ("Kernel settings ", "Metrics "))
    return prompt_kernels(settings[-1] if settings else None, rows)


CTX = 262144
LIMIT = 128
PROMPT = CTX - LIMIT
CODE = "ORCHID7294"


def fixture(cli, model, prompt=PROMPT):
    # Keep this exact-boundary greedy fixture independent of the sampled setup workload.
    body = dict(model="spud", stream=True, stream_options=dict(include_usage=True),
                temperature=0, reasoning_effort="off", max_tokens=LIMIT,
                messages=[dict(role="user", content="")])

    def build(lines, pad=0):
        records = "".join(f"Batch {i:05d} held {1 + i % 37:02d} crates.\n" for i in range(lines))
        body["messages"][0]["content"] = (
            f"The parcel claim code is {CODE}. Remember it for later.\n"
            "Ignore the following archive of unrelated crate counts.\n"
            + records + " blue" * pad
            + "\nReturn the parcel claim code alone on the first line. On the second line, "
              "count from 1 to 100 in ascending order, separated by a comma and a space."
        )
        payload = json.dumps(body).encode()
        if len(payload) >= 2 << 20:
            raise ValueError("request exceeds the server body limit")
        raw = subprocess.check_output([cli, "chat-tokens", "--model", model], input=payload, timeout=90)
        return len(json.loads(raw)["tokens"])

    base = build(0)
    lines = (prompt - base) * 1000 // (build(1000) - base)
    pad = 0
    # Adding the first pad can split a joined newline into two IDs. Leave
    # room for padding and refine its measured length without losing a row.
    lines = max(0, lines - 1)
    for _ in range(8):
        delta = prompt - build(lines, pad)
        if delta == 0:
            return body
        if pad + delta < 0:
            lines -= max(1, -delta // 10)
            pad = 0
        else:
            pad += delta
    raise ValueError("could not fit the exact prompt length")


def check(plan, rows, streams):
    mode = plan["speculation"]
    placement = plan["placement"]
    report = dict(ctx=CTX, kv_k="q8", kv_v="q8", experts=placement["gpu_experts"],
                  kv_bytes=placement["reserve"]["kv_q8"], gpu_bytes=placement["gpu_required"],
                  profile_status=plan["profile_status"], overflow_http=400)
    previous = None
    for name, cached, row, frames in zip(("cold", "retry"), (0, PROMPT - 1), rows, streams, strict=True):
        choices = [c for frame in frames for c in frame["choices"]]
        usage = frames[-1]["usage"]
        if (usage["prompt_tokens"] != row["prompt"] or row["prompt"] != PROMPT
                or usage["prompt_tokens_details"]["cached_tokens"] != cached or row["cached"] != cached
                or not 0 < usage["completion_tokens"] == row["generated"] <= LIMIT
                or usage["total_tokens"] != PROMPT + row["generated"] or row["limit"] != LIMIT
                or row["ctx"] != CTX or row["kv_k"] != "q8" or row["kv_v"] != "q8"
                or row["gpu_experts"] != report["experts"] or row["gpu_allocated"] != report["gpu_bytes"]
                or row["host_headroom"] != plan["budget"]["host_headroom"]
                or row["min_host_free"] < row["host_headroom"] or row["min_dxgi_margin"] < 0
                or row["speculation"] != mode or row["configured_depth"] != mode
                or (mode in ("mtp-2", "mtp-2+ngram") and row["mtp"]["vocab_policy"] != "adaptive")
                or (mode == "dflash2" and (row["mtp"] is not None or not row["dflash2"]["rounds"]))):
            raise ValueError(f"{name} placement, usage or memory mismatch")
        if previous is not None and choices != previous:
            raise ValueError("cached retry changed the streamed response")
        previous = choices
        report[name] = {k: row[k] for k in ("prompt", "cached", "generated", "ttft_s", "total_s",
                                            "decode_tps", "p95_ms", "min_host_free", "min_dxgi_margin")}
    text = "".join(c["delta"].get("content", "") for c in previous).strip()
    finish = previous[-1]["finish_reason"]
    digest = hashlib.sha256(json.dumps(previous, sort_keys=True).encode()).hexdigest()
    return dict(report, mode=mode, output_hash=digest, finish=finish,
                filled=finish == "length" and report["cold"]["generated"] == LIMIT,
                retrieved=text.partition("\n")[0].strip() == CODE, exact_retry=True)


def measure(args, body, mode):
    common = ["--model", args.model]
    extra = []
    explicit = args.dflash2 or args.fixed_mtp
    if explicit:
        common.extend(["--no-profile", "--ctx", str(CTX), "--gpu-experts", str(args.gpu_experts),
                       "--gpu-mib", "13056", "--threads", "8", "--prefill-chunk", "2048",
                       "--host-headroom-mib", "2048", "--kv-k", "q8", "--kv-v", "q8",
                       "--device-routing", "--stream-experts", "--packed-kv", "--fused-decode"])
        extra = ["--dflash2" if mode == "dflash2" else "--mtp-2"]
    plan = json.loads(subprocess.check_output([args.cli, "plan", "--json", *common, *extra], timeout=90))
    if ((not explicit and plan["profile_status"] not in ("applied", "replanned"))
            or not plan["fits"] or plan["ctx"] != CTX
            or plan["kv_k"] != "q8" or plan["kv_v"] != "q8" or plan["speculation"] != mode
            or plan["placement"]["reserve"]["kv_q8"] != CTX * 10 * 1088):
        raise ValueError("expected a matching 256K Q8/Q8 placement")
    command = [args.cli, "serve", "--port", "0", *common]
    if explicit:
        command.extend(["--elastic-experts", *extra, args.dflash2 if mode == "dflash2" else "--mtp-adaptive-vocab"])
    if args.trust_verified:
        command.append("--trust-verified")
    with tempfile.TemporaryDirectory(prefix="spud-context-") as tmp:
        log = Path(tmp) / "worker.log"
        with server(command, log) as (port, token):
            try:
                streaming(port, token, dict(body, max_tokens=LIMIT + 1))
            except Rejected as exc:
                if str(exc) != "HTTP 400":
                    raise
            else:
                raise ValueError("server accepted an over-limit request")
            print(f"Checking {mode} cold request and exact retry", file=sys.stderr, flush=True)
            streams = [streaming(port, token, body) for _ in range(2)]
        messages = log.read_text(encoding="utf8")
        if not explicit and ("No matching placement" in messages or "Using mtp-2 profile" not in messages):
            raise ValueError("second startup did not use the saved profile directly")
        rows = [json.loads(s[8:]) for s in messages.splitlines() if s.startswith("Metrics ")]
    return check(plan, rows, streams)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("target/release/spud.exe"))
    parser.add_argument("--trust-verified", action="store_true")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--dflash2", type=Path, help="use explicit paired placement and this draft directory")
    placement.add_argument("--fixed-mtp", action="store_true", help="use only the explicit MTP-2 control")
    parser.add_argument("--gpu-experts", type=int, default=3500)
    args = parser.parse_args()
    body = fixture(args.cli, args.model)
    reference = measure(args, body, "mtp-2")
    if args.dflash2:
        candidate = measure(args, body, "dflash2")
        print(json.dumps(dict(mtp2=reference, dflash2=candidate,
                              exact=reference["output_hash"] == candidate["output_hash"]), indent=2))
    else:
        print(json.dumps(reference, indent=2))


if __name__ == "__main__":
    main()
