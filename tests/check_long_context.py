"""Measure cold retrieval and cached replay at 32K, 128K and the 256K boundary."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import check_context_limit as api


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tokens(args, body):
    raw = subprocess.check_output([args.cli, "chat-tokens", "--model", args.model],
                                  input=json.dumps(body).encode(), timeout=90)
    return len(json.loads(raw)["tokens"])


def stations(args, n):
    labels = ["Amber", "Birch", "Coral", "Dune", "Elm"]
    depths = [.05, .25, .50, .75, .95]
    codes = []
    for label in labels:
        seed = hashlib.sha256(f"{n}-{label}".encode()).hexdigest()[:8]
        codes.append(str(int(seed, 16) % 900000 + 100000))

    def build(lines, padding=0):
        mapping = {int(lines * d): (name, code) for d, name, code in zip(depths, labels, codes)}
        parts = ["Read the archive and remember the five station passcodes. Ignore all the shipment counts.\n"]
        for i in range(lines):
            if i in mapping:
                name, code = mapping[i]
                parts.append(f"Station {name} has passcode {code}.\n")
            parts.append(f"Batch {i:05d} held {1 + i % 37:02d} crates.\n")
        parts.append(" blue" * padding + "\nReturn only the five passcodes on the first line in this order: "
                     "Amber, Birch, Coral, Dune, Elm. Separate them with spaces. "
                     "On the second line count from 1 to 100, separated by a comma and a space.")
        return dict(model="spud", temperature=0, reasoning_effort="off", stream=True, max_tokens=api.LIMIT,
                    messages=[dict(role="user", content="".join(parts))])

    first = tokens(args, build(100))
    lines = 100 + (n - first) * 1000 // (tokens(args, build(1100)) - first) - 2
    pad = 0
    for _ in range(10):
        body = build(lines, pad)
        delta = n - tokens(args, body)
        if delta == 0:
            return body, codes
        if pad + delta < 0:
            lines -= max(1, -delta // 10)
            pad = 0
        else:
            pad += delta
    raise ValueError("could not reach the requested station prompt length")


def prepare(args, kind, n):
    if kind == "parcel":
        body, expected = api.fixture(args.cli, args.model, n), [api.CODE]
    else:
        body, expected = stations(args, n)
    body["stream_options"] = dict(include_usage=True, include_timings=True, live_timings=True)
    if tokens(args, body) != n:
        raise ValueError("incorrect token count after chat formatting")
    return body, expected


def saved_request(args, name, n):
    data = json.loads((args.requests / f"{name}.request.json").read_text(encoding="utf8"))
    body = data["body"]
    if (data["prompt"] != n or digest(body) != data["request_sha256"] or tokens(args, body) != n
            or body["max_tokens"] != api.LIMIT or body["temperature"] != 0 or body["reasoning_effort"] != "off"):
        raise ValueError(f"{name} request changed or tokenizer mismatch")
    return body, data["expected"]


def grade(text, expected):
    line = text.partition("\n")[0].strip()
    actual = re.findall(r"\b\d{6}\b", line) if len(expected) > 1 else [line]
    return actual, sum(a == b for a, b in zip(actual, expected))


def placement_flags(experts, fixed_tile):
    if fixed_tile is None:
        return ["--auto-prefill", "--auto-gpu-experts", str(experts)]
    return ["--prefill-chunk", str(fixed_tile), "--gpu-experts", str(experts)]


def prompt_tokens(size):
    # Changing capacity must never truncate the frozen workload.
    return min(size * 1024, api.CTX - api.LIMIT)


def check_capacity(ctx, sizes, profile):
    if profile is not None and ctx != api.CTX:
        raise ValueError("profile replay requires the original 256K capacity")
    if not max(map(prompt_tokens, sizes)) + api.LIMIT <= ctx <= 1048576:
        raise ValueError("capacity must fit every selected prompt plus its full output allowance, up to 1M")


def placement_matches(row, experts, fixed_tile, profile=None):
    if profile is not None:
        s = profile["settings"]
        return (row["gpu_experts"] == s["gpu_experts"] and row["prefill_tile"] == s["prefill_chunk"]
                and row["threads"] == s["threads"] and row["ple_queue_depth"] == s["ple_queue_depth"]
                and row["host_headroom"] == s["host_headroom_mib"] << 20)
    if fixed_tile is None:
        return row["gpu_experts"] <= experts and row["prefill_tile"] in (4096, 8192)
    return row["gpu_experts"] == experts and row["prefill_tile"] == fixed_tile


def saved_profile(args):
    # --show resolves the current build, pack, hardware and environment key without tuning.
    profile = json.loads(subprocess.check_output(
        [args.cli, "optimize", "--model", args.model, "--environment", args.profile_environment, "--show"],
        timeout=90))
    s = profile["settings"]
    if (profile["profile_status"] != "applied" or profile["environment"] != args.profile_environment
            or profile["speculation"] != "mtp-2" or s["ctx"] != api.CTX or s["kv_v"] != "q8"
            or profile["effective_gpu_experts"] != s["gpu_experts"]):
        raise ValueError("expected an applied 256K Q8/Q8 MTP-2 profile without overrides")
    return profile


def check_profile_startup(profile, lines, kernels):
    # A guarded default can also log "Using ... profile". Check the saved file
    # and final load. Only a saved profile enables wide experts and stage 16
    # on an otherwise unconfigured P0 serve command.
    raw = Path(profile["profile_path"]).read_bytes()
    saved = json.loads(raw)
    loads = [line for line in lines if line.startswith("Using mtp-2 profile with ")]
    expected = f'Using mtp-2 profile with {profile["settings"]["gpu_experts"]} GPU experts'
    if (not loads or loads[-1] != expected or not kernels.get("wide_experts") or not kernels.get("stage_16")
            or any(line.startswith(("Ignoring invalid placement profile", "No matching placement",
                                    "Saved expert count no longer fits")) for line in lines)
            or any(saved[k] != profile[k] for k in ("profile_key", "environment", "settings", "speculation"))):
        raise ValueError("saved profile changed or was not applied at startup")
    return dict(profile_key=profile["profile_key"], profile_sha256=hashlib.sha256(raw).hexdigest())


def serve_command(args):
    command = [str(args.cli), "serve", "--model", str(args.model), "--port", "0"]
    if args.profile_environment is not None:
        command.append("--no-auto-tune")
    else:
        command.extend(["--no-profile", "--ctx", str(args.ctx), "--threads", "8", "--host-headroom-mib", "2048",
                        "--stream-experts", "--wide-experts", "--stage-16", "--packed-kv", "--fused-decode",
                        "--device-routing", "--kv-k", "q8", "--kv-v", "q8", "--mtp-2", "--gpu-prompt-groups",
                        "--elastic-experts", "--mtp-adaptive-vocab", *placement_flags(args.experts, args.fixed_tile)])
        if args.legacy_rdna4:
            command.append("--rdna4")
        if args.wmma_scores:
            command.append("--wmma-scores")
        if args.exact_scores and args.has_exact_flag:
            command.append("--exact-scores")
        if getattr(args, "prefill_loan", False):
            command.append("--prefill-loan")
        if getattr(args, "replay_delta", False):
            command.append("--replay-delta")
    if getattr(args, "q8_prompt", False):
        command.append("--q8-prompt")
    if args.trust_verified:
        command.append("--trust-verified")
    if getattr(args, "check_bandwidth", False):
        command.append("--check-bandwidth")
    command.extend(["--environment", args.profile_environment or "review-pr23"])
    return command


def measure(args, name, n, body, expected):
    profile = saved_profile(args) if args.profile_environment is not None else None
    command = serve_command(args)
    log = args.out / f"{name}.log"
    rows = []
    start = time.monotonic()
    with api.server(command, log) as (port, key):
        startup = time.monotonic() - start
        prefix = "Kernel settings "
        lines = log.read_text(encoding="utf8").splitlines()
        settings = [json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]
        if (not settings or not settings[-1]["rdna4"]
                or settings[-1].get("wmma_scores", False) != (not args.exact_scores)):
            raise ValueError(f"{name} unexpected index score precision")
        asked = getattr(args, "q8_prompt", False)
        if settings[-1].get("q8_prompt", asked) != asked:
            raise ValueError(f"{name} unexpected prompt kernels")
        evidence = check_profile_startup(profile, lines, settings[-1]) if profile is not None else {}
        if n + api.LIMIT == args.ctx:
            try:
                api.streaming(port, key, dict(body, max_tokens=api.LIMIT + 1))
            except api.Rejected as error:
                if str(error) != "HTTP 400":
                    raise
            else:
                raise ValueError("server accepted an over-limit request")
        for cached in (0, n - 1):
            frames = api.streaming(port, key, body)
            usage = frames[-1]["usage"]
            metrics = [json.loads(s[8:]) for s in log.read_text(encoding="utf8").splitlines()
                       if s.startswith("Metrics ")]
            row = metrics[-1]
            api.prompt_kernels(settings[-1], [row])
            if (len(metrics) != len(rows) + 1 or row["prompt"] != n or usage["prompt_tokens"] != n
                    or row["cached"] != cached or usage["prompt_tokens_details"]["cached_tokens"] != cached
                    or row["ctx"] != args.ctx or row["limit"] != api.LIMIT
                    or not 0 < row["generated"] == usage["completion_tokens"] <= api.LIMIT
                    or not row["greedy"] or row["thinking"] or row["kv_k"] != "q8" or row["kv_v"] != "q8"
                    or row["speculation"] != "mtp-2" or not row["elastic"] or row["mtp"]["vocab_policy"] != "adaptive"
                    or row["min_host_free"] < row["host_headroom"] or row["min_dxgi_margin"] < 0
                    or (getattr(args, "replay_delta", False) and row.get("delta_reclaimed_bytes", 0) <= 0)
                    or not placement_matches(row, args.experts, args.fixed_tile, profile)):
                raise ValueError(f"{name} placement, memory or token accounting mismatch")
            choices = [c for frame in frames for c in frame["choices"]]
            text = "".join(c["delta"].get("content", "") for c in choices).strip()
            actual, hits = grade(text, expected)
            row.update(prefill_tps=frames[-1]["timings"]["prefill_tps"], output=text, found=actual,
                       hits=hits, exact=actual == expected, choices_sha256=digest(choices),
                       finish=choices[-1]["finish_reason"])
            rows.append(row)
    return dict(case=name, binary_sha256=hashlib.sha256(args.cli.read_bytes()).hexdigest(),
                model=args.model.name, command=command[6:], request_sha256=digest(body), expected=expected,
                startup_s=startup, cold=rows[0], retry=rows[1], same_output=rows[0]["output"] == rows[1]["output"],
                same_choices=rows[0]["choices_sha256"] == rows[1]["choices_sha256"], **evidence)


def summary(result):
    cold, retry = result["cold"], result["retry"]
    expected = result["expected"]
    actual, hits = grade(cold["output"], expected)
    keys = ("ctx", "prompt", "generated", "prefill_tile", "gpu_experts", "ttft_s", "prefill_tps", "decode_tps",
            "p95_ms", "total_s", "min_host_free", "min_dxgi_margin")
    return dict(case=result["case"], prompt_kernels=cold.get("prompt_kernels", "q8"),
                **{k: cold[k] for k in keys}, expected=" ".join(expected),
                found=" ".join(actual), hits=hits, exact=actual == expected, retry_ttft_s=retry["ttft_s"],
                retry_cached=retry["cached"], same_output=cold["output"] == retry["output"],
                same_choices=cold["choices_sha256"] == retry["choices_sha256"],
                request_sha256=result["request_sha256"], binary_sha256=result["binary_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cli", type=Path, default=Path("target/release/spud.exe"))
    parser.add_argument("--out", required=True, type=Path, help="new directory for requests and results")
    parser.add_argument("--requests", type=Path, help="read frozen *.request.json files instead of generating prompts")
    parser.add_argument("--sizes", nargs="+", type=int, choices=(32, 128, 256), default=[32, 128, 256])
    parser.add_argument("--ctx", type=int, default=api.CTX,
                        help="allocated positions (default 262144), keeps the selected request lengths intact")
    parser.add_argument("--cases", nargs="+", choices=("parcel", "multi"), default=["parcel", "multi"])
    parser.add_argument("--experts", type=int, help="GPU expert ceiling or fixed count (default 2850)")
    parser.add_argument("--fixed-tile", type=int, choices=(512, 1024, 2048, 4096, 8192),
                        help="lock both tile and --experts for a replay without automatic placement")
    parser.add_argument("--profile-environment", metavar="NAME",
                        help="require a matching saved 256K Q8/Q8 MTP-2 profile and skip first-start tuning")
    scores = parser.add_mutually_exclusive_group()
    scores.add_argument("--wmma-scores", action="store_true", help="explicitly request the WMMA default")
    scores.add_argument("--exact-scores", action="store_true", help="use FP32 page scores, including on older builds")
    parser.add_argument("--trust-verified", action="store_true", help="only for an unchanged verified pack and sidecar")
    parser.add_argument("--prefill-loan", action="store_true", help="enable cold prefill KV loan in manual mode")
    parser.add_argument("--replay-delta", action="store_true", help="enable DeltaNet factor replay in manual mode")
    parser.add_argument("--q8-prompt", action="store_true",
                        help="run long prompt tiles on the earlier Q8 kernels, as in the frozen P0 results")
    parser.add_argument("--check-bandwidth", action="store_true", help="request startup diagnostics with fixed placement")
    parser.add_argument("--prepare-only", action="store_true", help="write requests and answers without inference")
    args = parser.parse_args()
    try:
        check_capacity(args.ctx, args.sizes, args.profile_environment)
    except ValueError as exc:
        parser.error(str(exc))
    if args.check_bandwidth and args.fixed_tile is None:
        parser.error("--check-bandwidth requires --fixed-tile for this replay")
    if args.profile_environment is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", args.profile_environment):
            parser.error("invalid --profile-environment name")
        if args.experts is not None or args.fixed_tile is not None or args.wmma_scores or args.exact_scores or args.prefill_loan or args.replay_delta:
            parser.error("--profile-environment cannot be combined with placement or score overrides")
    elif args.experts is None:
        args.experts = 2850
    if not args.prepare_only and args.profile_environment is None:
        help_text = subprocess.check_output([args.cli, "serve", "--help"])
        args.legacy_rdna4 = b"--rdna4" in help_text
        args.has_exact_flag = b"--exact-scores" in help_text
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for kind in args.cases:
        for size in args.sizes:
            n = prompt_tokens(size)
            name = f"{size}k-{kind}"
            body, expected = saved_request(args, name, n) if args.requests else prepare(args, kind, n)
            request = dict(prompt=n, body=body, expected=expected, request_sha256=digest(body))
            (args.out / f"{name}.request.json").write_text(json.dumps(request, indent=2), encoding="utf8")
            print(name, n, expected, flush=True)
            if args.prepare_only:
                continue
            result = measure(args, name, n, body, expected)
            (args.out / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf8")
            row = summary(result)
            rows.append(row)
            with (args.out / "results.csv").open("w", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerows(rows)
            print(row, flush=True)
    if any(not (r["exact"] and r["same_choices"]) for r in rows):
        raise SystemExit("retrieval or replay mismatch, see results.csv")


if __name__ == "__main__":
    main()
