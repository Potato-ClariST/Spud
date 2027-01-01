"""Shared measurements for uncached local long prompts (default 256K Q8/Q8)."""
import hashlib
import json
import time

from check_context_limit import streaming
from muse.serve import require


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def measure(worker, family, body, *, token_arrivals=None, record_cache_hits=False, phase=None,
            expected_ctx=262144, expected_kv=("q8", "q8")):
    worker.idle()
    start = time.perf_counter()
    arrivals = {}

    def progress(frame):
        count = frame.get("progress", {}).get("generated", 0)
        if count:
            arrivals.setdefault(count, time.perf_counter() - start)

    frames = streaming(worker.port, worker.headers["Authorization"].removeprefix("Bearer "), body,
                       on_frame=progress)
    elapsed = time.perf_counter() - start
    choices = [choice for frame in frames for choice in frame["choices"]]
    channels = ["".join(c["delta"].get(k) or "" for c in choices)
                for k in ("reasoning", "reasoning_content", "content")]
    if phase is not None:
        count = 0
        for frame in frames:
            now = frame.get("progress", {}).get("generated", 0)
            for choice in frame["choices"]:
                delta = choice["delta"]
                for key in ("reasoning", "reasoning_content", "content"):
                    if delta.get(key):
                        phase.setdefault(key, [count, now])
                        phase["last_"+key] = [count, now]
            count = max(count, now)
    usage, timings = frames[-1]["usage"], frames[-1]["timings"]
    metrics = worker.event("Metrics" if family == "Qwen4" else f"{family} metrics")
    result = dict(client_s=elapsed, timings=timings, usage=usage, worker=metrics,
                  finish=choices[-1]["finish_reason"], request_sha256=digest(json.dumps(body)),
                  channels_sha256=digest(json.dumps(channels)), answer_sha256=digest(channels[-1]))
    count = usage["completion_tokens"]
    if token_arrivals is not None:
        token_arrivals.update(arrivals)
    if 1 in arrivals and count in arrivals and arrivals[count] > arrivals[1]:
        result["client_ttft_s"] = arrivals[1]
        result["client_decode_tps"] = (count-1)/(arrivals[count] - arrivals[1])
    require(metrics["prompt"] == usage["prompt_tokens"] and
            metrics["generated"] == usage["completion_tokens"], "usage")
    require(metrics["cached"] == usage["prompt_tokens_details"]["cached_tokens"]
            and (record_cache_hits or metrics["cached"] == 0), "cached")
    require(metrics["ctx"] == expected_ctx and (metrics["kv_k"], metrics["kv_v"]) == expected_kv, "context or KV")
    require(metrics["speculation"] == timings["speculation"], "speculation report")
    return result, channels[-1]


def expected_experts(saved):
    # optimize --show reprices a saved split when BasinKV frees GPU memory.
    # Compare the worker with that independent plan, including any live retry.
    return saved.get("effective_gpu_experts", saved["settings"]["gpu_experts"])


def startup(worker, family, saved):
    require(saved["profile_status"] == "applied", "no applied profile")
    log = worker.log.read_text(encoding="utf8", errors="replace")
    placement = saved["settings"]
    if family == "Qwen4":
        require(f"Using {saved['speculation']} profile with {expected_experts(saved)} GPU experts" in log,
                "worker changed Qwen4 placement")
    else:
        require(f"Using applied direct profile with {placement['prefill_chunk']} prompt rows" in log
                and saved["profile_key"] in log, "wrong live direct profile")


def check_mode(m, family, mode, saved):
    require(m["speculation"] == mode, f"expected {mode}")
    if saved:
        placement = saved["settings"]
        require(m["ctx"] == placement["ctx"], "wrong live context")
        if family == "Qwen4":
            require(m["gpu_experts"] == expected_experts(saved), "live expert count mismatch")
        else:
            require(m["tile"] == placement["prefill_chunk"], "worker changed tile size")
    if mode == "dflash2":
        stats = m["dflash2"] if family == "Qwen4" else m["lookup"]
        require(stats["proposed"] > 0, "no draft")
