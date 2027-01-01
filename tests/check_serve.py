"""Run the resident server on an ephemeral loopback port with the UD pack."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import secrets
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from check_context_limit import prompt_kernels


def general_tasks():
    fixtures = Path(__file__).resolve().parents[1] / "tools/spud-bench/src/native/fixtures.json"
    return json.loads(fixtures.read_text(encoding="utf8"))["general"]


# Grade the shared inputs independently of the Rust comparison runner.
def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def passed(name, output):
    text = output.strip()
    if name == "summary":
        bullets = re.findall(r"^\s*(?:[-*•]|\d+[.)])\s+\S", text, re.M)
        facts = ("13 may", "cedar hall", "10:00", "16:00", "48", "free", "visits@example.org")
        return (len(bullets) == 4 and all(term in text.lower() for term in facts)
                and not re.search(r"\b6 may\b|old library", text, re.I))
    if name == "hk":
        compact = re.sub(r"\s", "", text)
        return (all(term in compact for term in ("青松苑", "8月16日", "第3座", "上午9時",
                                                "下午2時", "水缸", "23456789"))
                and re.search(r"儲(?:水|備(?:所需|足夠|充足)?(?:食用|食|用)?水)", compact) is not None
                and not re.search(r"(?:毋須|無需|無須|不用|唔使)(?:提前|預先)?儲", compact)
                and re.search(r"停水|暫停供水|供水[^。！？]{0,30}暫停", compact) is not None
                and not re.search("[A-Za-z时层储区户电询请预]", compact))
    if name in ("arithmetic", "dialogue"):
        fields = [field.strip() for field in text.split("|")]
        return fields == (["351", "17", "11"] if name == "arithmetic"
                          else ["Friday", "18:30", "Willow Room", "Kai"])
    if name == "extraction":
        try:
            rows = json.loads(text, object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            return False
        expected = [{"name": person, "arrival": arrival, "guests": guests}
                    for person, arrival, guests in (("Mo", "10:15", 1), ("Ana", "11:45", 2), ("Li", "14:30", 3))]
        return rows == expected and all(type(row["guests"]) is int for row in rows)
    if name == "story":
        return (180 <= len(text.split()) <= 260 and len(re.split(r"\n\s*\n", text)) == 3
                and all(term in text.lower() for term in ("blue feather", "tide clock", "heron"))
                and text.endswith("The harbour kept its time."))
    raise ValueError(f"unknown case {name}")


def check_auxiliary(send, base):
    # Compare an interrupted conversation with a fully independent cold run.
    aux = dict(base, messages=[dict(role="user", content=" blue" * 263 +
                     "\nWrite a short title and explain it in 30 words.")], max_tokens=40)
    main = dict(base, tools=[dict(type="function", function=dict(name="lookup",
                parameters=dict(type="object", properties={})))], max_tokens=48,
                messages=[dict(role="user", content=" hello" * 1500 +
                               "\nWithout calling any tool, reply exactly OK.")])
    cold = send(aux)
    first = send(main)
    assert first["usage"]["prompt_tokens"] > 1024
    follow = dict(main, messages=[*main["messages"], first["choices"][0]["message"],
                  dict(role="user", content="Count from 1 to 80 in ascending order.")])
    control = send(follow)
    cached = control["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= first["usage"]["prompt_tokens"]
    send(base)  # Clear both resume points with an unrelated short prompt.
    assert send(main)["choices"] == first["choices"]
    for budget in (40, 4096):
        extra = send(dict(aux, max_tokens=budget))
        assert not extra["usage"]["prompt_tokens_details"]["cached_tokens"]
        assert extra["choices"][0]["message"]["content"].startswith(cold["choices"][0]["message"]["content"])
        if budget == 40:
            assert extra["choices"] == cold["choices"]
            resumed = send(follow)
            assert resumed["usage"]["prompt_tokens_details"]["cached_tokens"] == cached
            assert resumed["choices"] == control["choices"]
        else:
            retry = send(follow)
            assert retry["usage"]["prompt_tokens_details"]["cached_tokens"] == retry["usage"]["prompt_tokens"] - 1
            assert retry["choices"] == control["choices"]
    print("Cold auxiliary output, live continuation and exact retry passed", flush=True)


def check(url, key, streamed, elastic, mtp=False, general=None, auxiliary=False):
    def send(body=None, path="/v1/chat/completions", auth=True, status=200):
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = "Bearer " + key
        req = Request(url + path, None if body is None else json.dumps(body).encode(), headers)
        try:
            response = urlopen(req, timeout=60)
        except HTTPError as e:
            error = json.load(e)
            assert e.code == status, (e.code, error)
            return error
        assert status == 200, response.status
        if body and body.get("stream"):
            return response
        with response:
            return json.load(response)

    def stream(body, live=False):
        events = []
        options = dict(include_usage=True, live_timings=live, include_timings=live)
        with send(dict(body, stream=True, stream_options=options)) as response:
            for line in response:
                if line.startswith(b"data: "):
                    if line.strip() == b"data: [DONE]":
                        break
                    events.append(json.loads(line[6:]))
            else:
                raise AssertionError("missing [DONE]")
        assert events[-1]["choices"] == []
        assert len({e["id"] for e in events}) == 1
        progress = [e["progress"] for e in events if "progress" in e]
        if live:
            assert progress and progress[-1]["generated"] > 0
            assert events[-1]["timings"]["decode_tps"] > 0
            assert events[-1]["timings"]["speculation"] == (mtp if isinstance(mtp, str) else f"mtp-{mtp}")
            assert all(p["prefill_tps"] > 0 for p in progress)
            assert all(a["generated"] <= b["generated"] for a, b in zip(progress, progress[1:]))
        else:
            assert not progress
        choices = [e["choices"][0] for e in events[:-1] if "progress" not in e]
        assert choices[0]["delta"]["role"] == "assistant"
        return [c["delta"] for c in choices], choices[-1]["finish_reason"], events[-1]["usage"]

    assert "error" in send(path="/health", auth=False, status=401)
    health = send(path="/health")
    assert health["status"] == "ok" and not health["busy"] and not health["queued"]
    info = send(path="/v1/models")["data"][0]
    assert info["id"] == "spud"
    if not info["vision"]:
        content = [dict(type="image_url", image_url=dict(url="data:image/png;base64,YWJj"))]
        request = dict(model="spud", messages=[dict(role="user", content=content)])
        assert "--mmproj" in send(request, status=400)["error"]["message"]
    base = dict(model="spud", messages=[dict(role="user", content="Reply exactly OK.")],
                temperature=0, reasoning_effort="off", max_tokens=16)
    if auxiliary:
        return check_auxiliary(send, base)
    first = send(base)
    message = first["choices"][0]["message"]
    assert message["content"].startswith("OK") and "reasoning_content" not in message
    assert first["choices"][0]["finish_reason"] == "stop"
    for change in [dict(model="unknown"), dict(n=2), dict(stop=""), dict(max_tokens=5000),
                   dict(messages=[]), dict(enable_thinking=True), dict(temperature=-1),
                   dict(messages=[dict(role="user", content=[dict(type="image_url")])])]:
        assert "error" in send({**base, **change}, status=400)
    deltas, reason, usage = stream(base)
    assert reason == "stop"
    assert "".join(d.get("content", "") for d in deltas) == message["content"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1
    stopped = send(dict(base, stop=["never", "OK"]))
    assert stopped["choices"][0]["message"]["content"] == ""
    assert stopped["choices"][0]["finish_reason"] == "stop"
    print("Authentication, validation, cold/replayed stream, usage and stop passed", flush=True)

    thinking = dict(base, reasoning_effort="high", max_tokens=3,
                    messages=[dict(role="user", content="Prove the prime number theorem.")])
    deltas, reason, usage = stream(thinking)
    assert usage["completion_tokens"] == 3 and reason == "length"
    assert any(d.get("reasoning_content") for d in deltas)
    assert not any(d.get("content") for d in deltas)
    sampled = dict(base, temperature=0.7, top_p=0.9, top_k=20, seed=42)
    assert send(sampled)["choices"] == send(sampled)["choices"]
    print("Reasoning, length limit and seeded replay passed", flush=True)

    if mtp:
        # Force a stop early in a high-acceptance burst, then request
        # the same prompt with a different output reservation.
        numbers = dict(base, max_tokens=48, messages=[dict(role="user", content=(
            "Repeat exactly, without explanation: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10"))])
        compare = dict(sampled, messages=numbers["messages"], max_tokens=32, frequency_penalty=0.1)
        sampled_reply = send(compare)
        deltas, reason, usage = stream(dict(compare, mtp_sampling=False), live=True)
        assert "".join(d.get("content", "") for d in deltas) == sampled_reply["choices"][0]["message"]["content"]
        assert usage["completion_tokens"] == sampled_reply["usage"]["completion_tokens"]
        original = send(numbers)
        text = original["choices"][0]["message"]["content"]
        assert text.startswith("1, 2, 3"), text
        # Include both interior positions of a lookup burst. Earlier stops
        # can precede the first four-token match or land on the bonus.
        for stop in [",", ", 2", "3,", "3, ", "3, 4", "5,", "6, "]:
            deltas, reason, usage = stream(dict(numbers, stop=[stop]))
            assert reason == "stop"
            assert "".join(d.get("content", "") for d in deltas) == text.split(stop)[0]
            assert usage["completion_tokens"] < original["usage"]["completion_tokens"]
            replay = send(numbers)
            assert replay["choices"] == original["choices"]
            assert replay["usage"]["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1
        for limit in (1, 2, 3, 4, 5, 6, 7):
            item = send(dict(numbers, max_tokens=limit))
            assert item["usage"]["completion_tokens"] == limit
            assert item["choices"][0]["finish_reason"] == "length"
            assert text.startswith(item["choices"][0]["message"]["content"])
        print("Speculative stop, retry and output limits passed", flush=True)

    if streamed:
        # Two full tiles, a prefetched suffix, then the separate checkpoint
        # token. Retry must reuse exactly the first n-1 tokens.
        bulk = dict(base, max_tokens=4, messages=[dict(
            role="user", content=(" hello" * 1200) + "\nReply exactly OK.")])
        cold = send(bulk)
        warm = send(bulk)
        assert cold["usage"]["prompt_tokens"] >= 1152
        assert cold["choices"] == warm["choices"]
        assert warm["usage"]["prompt_tokens_details"]["cached_tokens"] == cold["usage"]["prompt_tokens"] - 1
        print("Streamed multi-tile prompt and exact retry passed", flush=True)
        if elastic:
            # Promote on a new conversation, re-lend after a rollback, then
            # exhaust the reservation and return to the original budget.
            prompt = dict(base, max_tokens=64, messages=[dict(
                role="user", content=" hello" * 1350 + "\nReply exactly OK.")])
            full = send(prompt)
            n = full["usage"]["prompt_tokens"]
            for budget in (64, 4096 - n, 64):
                replay = send(dict(prompt, max_tokens=budget))
                assert replay["choices"] == full["choices"]
                assert replay["usage"]["prompt_tokens_details"]["cached_tokens"] == n - 1
            assert send(base)["choices"] == first["choices"]
            # Continue past the prior reservation after an in-decode refresh.
            # Speculative refresh waits for 64 committed steps and needs
            # 64 more output slots, including a possible burst overshoot.
            deep_limit = 160 if mtp else 80
            deep = dict(thinking, max_tokens=deep_limit, chat_template_kwargs=dict(preserve_thinking=True))
            original = send(deep)
            assert original["usage"]["completion_tokens"] == deep_limit
            assert send(deep)["choices"] == original["choices"]
            grown = dict(deep, max_tokens=128, messages=[*deep["messages"],
                         original["choices"][0]["message"],
                         dict(role="user", content=" More detail." * 96)])
            assert send(grown)["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
            print("Elastic promotion, resized retry and cold restart passed", flush=True)

    long = dict(base, stream=True, messages=[dict(
        role="user", content=" world" * (2800 if streamed else 400))])
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        with send(long) as response:
            assert response.readline().startswith(b"data: ")
            if health["queue_size"]:
                pending = pool.submit(send, base)
                deadline = time.monotonic() + 3
                while not send(path="/health")["queued"]:
                    assert not pending.done() and time.monotonic() < deadline, "no queued retry"
                    time.sleep(0.01)
            else:
                assert "error" in send(base, status=429)
            if streamed:
                # Let the initial demand reads advance into multi-tile prefill.
                time.sleep(0.35)
        start = time.monotonic()
        retry = pending.result(timeout=12) if pending else send(base)
    assert time.monotonic() - start < 12, "cancelled prompt still executing"
    assert retry["choices"] == first["choices"]
    assert retry["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert send(path="/health")["queued"] == 0
    print("Disconnect during prefill and overlapping retry passed", flush=True)

    with send(dict(thinking, stream=True, max_tokens=256)) as response:
        for line in response:
            if b'"reasoning_content"' in line:
                break
        else:
            raise AssertionError("no reasoning chunk before disconnect")
    assert send(base)["choices"] == first["choices"]
    print("Disconnect during generation and immediate retry passed", flush=True)

    tool = dict(type="function", function=dict(name="lookup", description="Look up a key.",
                parameters=dict(type="object", properties=dict(key=dict(type="string")), required=["key"])))
    request = dict(base, messages=[dict(role="user", content="Call lookup with key abc. If it fails, reply FAILED.")],
                   tools=[tool], max_tokens=100)
    deltas, reason, _ = stream(request)
    assert reason == "tool_calls", reason
    pieces = [call for d in deltas for call in d.get("tool_calls", [])]
    assert all(p["index"] == 0 for p in pieces)
    call = pieces[0]
    call.pop("index")
    assert call["function"]["name"] == "lookup"
    args = "".join(p["function"]["arguments"] for p in pieces)
    assert json.loads(args) == {"key": "abc"}
    call["function"]["arguments"] = args
    replay = send(request)["choices"][0]
    assert replay["finish_reason"] == "tool_calls"
    assert replay["message"]["tool_calls"][0]["function"] == call["function"]
    request["messages"].extend([
        dict(role="assistant", content="".join(d.get("content", "") for d in deltas), tool_calls=[call]),
        dict(role="tool", tool_call_id=call["id"], content="ERROR: lookup failed")])
    result = send(request)
    assert result["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    assert "FAILED" in result["choices"][0]["message"]["content"]
    print("Streaming tool call, error result and resumed follow-up passed", flush=True)

    if general:
        rows = []
        for name, messages in general_tasks().items():
            body = dict(base, messages=messages, max_tokens=512)
            first = send(body)
            choice = first["choices"][0]
            content = choice["message"]["content"]
            deltas, reason, usage = stream(body)
            assert "".join(d.get("content", "") for d in deltas) == content, name
            assert reason == choice["finish_reason"] == "stop", name
            assert usage["completion_tokens"] == first["usage"]["completion_tokens"], name
            assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] - 1
            rows.append(dict(case=name, text=content, passed=passed(name, content), tokens=usage["completion_tokens"],
                             sha256=hashlib.sha256(content.encode()).hexdigest()))
        general.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")
        print("General tasks matched streamed retries", flush=True)


def check_residency(rows, balanced=False):
    assert rows and all(r["elastic"] and r["device_routing"] for r in rows)
    assert any(r["swaps"] > 0 and not r["cached"] for r in rows)
    assert all(not r["swaps"] for r in rows if r["cached"])
    assert any(r["refreshed"] for r in rows)
    assert any(r["cached"] and r["copies"]["reused"] for r in rows)
    full = [r["copies"] for r in rows if r["prompt"] + r["limit"] == 4096]
    assert full and all(c["kv"] == c["index"] == 0 for c in full)
    assert len({r["gpu_allocated"] for r in rows}) == 1
    if balanced:
        assert all(r["balance"]["protected_tokens"] == 4096 for r in rows)
        assert any(r["copies"]["dedicated"] > 0 for r in rows)
        for row in rows:
            replica = row["copies"]
            assert replica["capacity"] == sum(replica[k] for k in ("kv", "index", "scratch", "dedicated", "skipped"))
            assert replica["dedicated"] <= row["balance"]["dedicated_slots"]
    assert all(r["mapped_bytes"] == r["mapped_triples"] * 1703936 for r in rows)


def check_speculation(rows, depth, policy, label):
    assert any(r["stop_rollback"] for r in rows)
    assert all(r["mtp"] is not None and r["speculation"] == label for r in rows)
    assert any(not r["greedy"] and r["mtp"]["proposed"] for r in rows)
    assert any(r["cached"] and r["mtp"] and r["mtp"]["proposed"] for r in rows)
    for row in rows:
        m = row["mtp"]
        if "+ngram" in label:
            assert m["ngram_accepted"] <= m["ngram_tested"] <= m["ngram_proposed"] <= (depth-1)*m["ngram_matches"]
            assert m["ngram_tested"] <= (depth-1)*m["second_tested"]
            assert m["ngram_accepted"] <= sum((i-1)*n for i,n in enumerate(m["accepted"]) if i>=2)
        assert m["shortlist"] is {"shortlist": True, "full": False}.get(policy)
        assert m["vocab_policy"] == policy
        assert sum(m[f"{key}_steps"] for key in ("full", "shortlist", "hk", "hybrid")) == m["draft_steps"]
        if policy in ("adaptive", "adaptive-two") and m["draft_steps"]:
            assert m["shortlist_steps"] > 0
            assert m["hybrid_steps"] == 0
            if m["hk_steps"] or m["full_steps"]:
                assert m["vocab_switches"] > 0
        assert row["generated"] - 1 <= m["observed_tokens"] <= row["generated"]
        assert max(m["outside_shortlist"], m["outside_hk"]) <= m["observed_tokens"]
        assert m["first_proposed"] <= m["proposed"] <= depth * m["first_proposed"]
        assert sum(m["accepted"][2:]) <= m["second_tested"] <= min(
            m["second_proposed"], sum(m["accepted"][1:]))
        if depth == 1:
            assert not m["accepted"][2]
        if not row["stop_rollback"]:
            assert sum((i + 1) * count for i, count in enumerate(m["accepted"])) in (
                row["generated"] - 1, row["generated"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("target/release/spud.exe"))
    parser.add_argument("--gpu-mib", type=int, default=12288)
    parser.add_argument("--queue-size", type=int, choices=range(9))
    parser.add_argument("--auxiliary", action="store_true", help="32K interrupted tool-prefix check")
    parser.add_argument("--cpu-activations", choices=("fp32", "q8-k"))
    parser.add_argument("--kv-v", choices=("q8", "q4", "nvfp4"), default="q8")
    parser.add_argument("--mtp", type=int, choices=(1, 2, 5))
    parser.add_argument("--mtp-vocab", choices=("full", "shortlist", "hk", "hybrid", "adaptive", "adaptive-two"))
    parser.add_argument("--general-report", type=Path, help="also replay the six non-code chats as SSE")
    parser.add_argument("--gpu-experts", type=int, help="fix the expert placement for API comparisons")
    switches = ("rdna4", "packed-kv", "fused-decode", "device-routing", "elastic-experts",
                "compact-routing", "gpu-prompt-groups", "early-stage", "stage-16",
                "balance-experts", "mtp-shortlist", "mtp-adaptive-vocab", "wide-experts", "wmma-scores", "exact-scores",
                "stream-experts", "trust-verified", "ngram", "ngram-5")
    for flag in switches:
        parser.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    lookup = args.ngram or args.ngram_5
    wide = args.ngram_5 or args.mtp == 5
    label = "+".join(([f"mtp-{args.mtp}"] if args.mtp else [])
                     + (["ngram-5" if wide else "ngram"] if lookup else []))
    if args.auxiliary and (not args.device_routing or not args.stream_experts or args.general_report):
        parser.error("--auxiliary requires streaming and device routing and runs separately from general tasks")
    ctx = 32768 if args.auxiliary else 4096
    command = [args.cli.resolve(), "serve", "--model", args.model, "--ctx", str(ctx),
               "--port", "0", "--gpu-mib", str(args.gpu_mib)]
    if args.cpu_activations:
        command.extend(["--cpu-activations", args.cpu_activations])
    if args.gpu_experts is not None:
        command.extend(["--gpu-experts", str(args.gpu_experts)])
    if args.queue_size is not None:
        command.extend(["--queue-size", str(args.queue_size)])
    key_format = "nvfp4" if args.kv_v == "nvfp4" else "q8"
    command.extend(["--kv-k", key_format, "--kv-v", args.kv_v])
    if args.mtp:
        command.append(f"--mtp-{args.mtp}")
    if args.mtp_vocab:
        command.extend(["--mtp-vocab", args.mtp_vocab])
    command.extend(f"--{flag}" for flag in switches if getattr(args, flag.replace("-", "_")))
    key = secrets.token_hex(24)
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        with log.open("wb") as stderr, subprocess.Popen(
                command, stderr=stderr, env=dict(os.environ, SPUD_API_KEY=key)) as server:
            try:
                deadline = time.monotonic() + 300
                while server.poll() is None and time.monotonic() < deadline:
                    lines = log.read_text().splitlines()
                    if lines and lines[-1].startswith("Serving spud on "):
                        check(lines[-1].split()[-1], key, args.stream_experts, args.elastic_experts,
                              label if lookup else args.mtp,
                              args.general_report, args.auxiliary)
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError("server failed to start")
            finally:
                server.terminate()
                # Releasing pinned model pages on Windows can outlast a short request.
                server.wait(timeout=60)
                report = log.read_text()
                print(report)
            metrics = [json.loads(line[8:]) for line in report.splitlines() if line.startswith("Metrics ")]
            prefix = "Kernel settings "
            *_, settings = [json.loads(line[len(prefix):]) for line in report.splitlines() if line.startswith(prefix)]
            assert settings["rdna4"]
            assert settings["compact_routing"] == args.compact_routing
            assert settings.get("gpu_prompt_groups", False) == args.gpu_prompt_groups
            assert settings["early_stage"] == args.early_stage
            assert settings.get("stage_16", False) == args.stage_16
            assert settings["wmma_scores"] == (not args.exact_scores)
            prompt_kernels(settings, metrics)
            assert metrics and all((m["kv_k"], m["kv_v"]) == (key_format, args.kv_v) for m in metrics)
            for m in metrics:
                assert m["queue_s"] >= 0 and m["ctx"] == ctx
                if m["stream"]:
                    assert 0 <= m["sse_send_s"] <= m["total_s"]
                else:
                    assert m["sse_send_s"] is None
                if m["generated"] > 1:
                    rate = (m["generated"] - 1) / (m["total_s"] - m["ttft_s"])
                    assert abs(m["decode_tps"] - rate) < 1e-6 and m["p95_ms"] >= 0
                else:
                    assert m["decode_tps"] is None and m["p95_ms"] is None
            if args.auxiliary:
                assert sum(m["preserved_tool_prefix"] for m in metrics) == 2
                return
            assert not any(m["preserved_tool_prefix"] for m in metrics)
            if args.elastic_experts:
                check_residency(metrics, args.balance_experts and args.gpu_experts is None)
            if lookup and not args.mtp:
                assert all(r["speculation"] == label and not r["mtp"] for r in metrics)
                assert any(r["stop_rollback"] for r in metrics)
                assert any(r["ngram"]["accepted"][-1] for r in metrics if not r["greedy"])
                for r in metrics:
                    d = r["ngram"]
                    rounds = sum(d["accepted"]) + d["plain_steps"]
                    hits = sum(i*n for i,n in enumerate(d["accepted"]))
                    assert d["verified_rows"] == rounds + d["proposed"]
                    assert 0 <= hits <= d["proposed"]
                    assert 0 <= rounds + hits - (r["generated"] - 1) <= (5 if wide else 2) * int(r["stop_rollback"])
            if args.mtp:
                policy = args.mtp_vocab or ("adaptive" if args.mtp_adaptive_vocab else
                                             "shortlist" if args.mtp_shortlist else "full")
                check_speculation(metrics, 5 if wide else args.mtp, policy, label)
                if lookup:
                    assert any(r["mtp"] and r["mtp"]["ngram_accepted"] for r in metrics)
                    assert any(r["mtp"] and r["mtp"]["ngram_proposed"] and r["stop_rollback"] for r in metrics)
                if args.general_report and policy == "adaptive":
                    names = list(general_tasks())
                    # The Hong Kong notice is requested once cold and once as
                    # an exact streamed retry. Both must reach the HK list.
                    general = metrics[-2 * len(names):]
                    start = 2 * names.index("hk")
                    cold, retry = general[start:start + 2]
                    assert not cold["cached"] and retry["cached"] == retry["prompt"] - 1
                    assert cold["mtp"]["hk_steps"] > 0
                    for key in ("hk_steps", "shortlist_steps", "full_steps", "vocab_switches"):
                        assert cold["mtp"][key] == retry["mtp"][key]


if __name__ == "__main__":
    main()
