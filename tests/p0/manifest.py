"""Audit frozen check_long_context records offline. No tokenization, models or workers.

--fixtures points to *.request.json files. --results points to *.json and optional
*.log files. Write a portable snapshot with --out, check the same archive with
--check, or compare selected replay outputs across builds with --compare.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path, PureWindowsPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_long_context import api, digest, grade

CASES = {f"{size}k-{kind}": min(size * 1024, api.CTX - api.LIMIT)
         for size in (32, 128, 256) for kind in ("parcel", "multi")}
KERNELS = ("rdna4 packed_kv stream_experts compact_routing gpu_prompt_groups gpu_prompt_softmax "
           "early_stage stage_16 host_gather wide_experts cpu_short_tiles fp32_scan fused_decode "
           "wmma_scores device_routing").split()


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def recorded_hash(value, length=64):
    require(isinstance(value, str) and len(value) == length and re.fullmatch("[0-9a-f]+", value),
            "invalid recorded hash")
    return value


def log_settings(path, rows):
    # Only export a small whitelist. Worker logs can contain absolute paths or URLs.
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf8").splitlines()
    metrics = [json.loads(line[8:]) for line in lines if line.startswith("Metrics ")]
    require(len(metrics) == 2 and all(isinstance(m, dict) and m and m.items() <= row.items()
                                      and m.get("prompt_kernels") == row.get("prompt_kernels")
                                      for m, row in zip(metrics, rows)),
            "worker metrics differ from result")
    settings = [json.loads(line[16:]) for line in lines if line.startswith("Kernel settings ")]
    require(all(isinstance(s, dict) for s in settings), "invalid kernel settings")
    flags = {k: settings[-1][k] for k in KERNELS if settings and k in settings[-1]}
    require(all(type(v) is bool for v in flags.values()), "invalid kernel flags")
    device = re.search(r"\| (gfx[0-9a-f]+) wave(\d+) \| HIP (\d+)$", "\n".join(lines), re.M)
    return dict(arch=device[1] if device else None, wave=int(device[2]) if device else None,
                hip_runtime=int(device[3]) if device else None, kernel_flags=flags or None)


def requested(command):
    # The command contains only explicit CLI arguments. Locks and automatic
    # adjustments may change the effective settings recorded in the metrics.
    if not command:
        return None
    require(isinstance(command, list) and all(isinstance(s, str) for s in command), "invalid command")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for key in ("gpu-experts", "auto-gpu-experts", "prefill-chunk", "threads", "host-headroom-mib",
                "ple-queue-depth", "gpu-mib", "host-mib"):
        parser.add_argument("--" + key, type=int)
    for key in ("auto-prefill", "no-profile", "trust-verified"):
        parser.add_argument("--" + key, action="store_true")
    try:
        args, _ = parser.parse_known_args(command)
    except argparse.ArgumentError:
        raise ValueError("invalid recorded CLI settings") from None
    args.experts_mode = ("fixed" if args.gpu_experts is not None else
                         "auto" if args.auto_gpu_experts is not None else None)
    args.prefill_mode = "fixed" if args.prefill_chunk is not None else "auto" if args.auto_prefill else None
    return vars(args)


def run_settings(row):
    fixed = dict(ctx=api.CTX, limit=api.LIMIT, greedy=True, thinking=False, kv_k="q8", kv_v="q8",
                 speculation="mtp-2", elastic=True)
    require(fixed.items() <= row.items() and row["mtp"]["vocab_policy"] == "adaptive",
            "unexpected retrieval configuration")
    placement = {k: row[k] for k in ("prefill_tile", "gpu_experts", "threads", "ple_queue_depth", "host_headroom")}
    require(all(type(v) is int and v >= 0 for v in placement.values()), "invalid placement")
    require(row["min_host_free"] >= row["host_headroom"] and row["min_dxgi_margin"] >= 0,
            "memory guard violated")
    return dict(**fixed, **placement, vocab_policy="adaptive")


def prompt_kernels(rows, settings, command):
    """The prompt kernels of a run. A build that logs the switch must have run
    what the command says."""
    settings = settings[-1] if settings else None
    kernels = api.prompt_kernels(settings, rows)
    if command:
        # Only a build without the switch has the Q8 kernels unasked.
        unasked = kernels == "q8" and (settings or {}).get("q8_prompt") is None
        require(unasked or (kernels == "q8") == ("--q8-prompt" in command), "prompt kernels differ from the command")
    return kernels


def audit(fixtures, results, name):
    request = (fixtures / f"{name}.request.json").read_bytes()
    fixture = json.loads(request)
    result = json.loads((results / f"{name}.json").read_bytes())
    body, expected, n = fixture["body"], fixture["expected"], CASES[name]
    require(result["case"] == name and fixture["prompt"] == n, "wrong case or length")
    require(digest(body) == fixture["request_sha256"] == result["request_sha256"], "request digest mismatch")
    require(body["max_tokens"] == api.LIMIT and body["temperature"] == 0 and body["reasoning_effort"] == "off"
            and body["stream"] and len(body["messages"]) == 1 and isinstance(body["messages"][0]["content"], str),
            "unexpected request settings")
    require(result["expected"] == expected and len(expected) == (5 if name.endswith("multi") else 1),
            "inconsistent answer key")

    cold, retry = result["cold"], result["retry"]
    config = run_settings(cold)
    require(config == run_settings(retry), "settings changed during replay")
    outputs = {}
    for mode, row, cached in (("cold", cold, 0), ("retry", retry, n - 1)):
        require(row["prompt"] == n and row["cached"] == cached and type(row["generated"]) is int
                and 0 < row["generated"] <= api.LIMIT and isinstance(row["output"], str),
                f"{mode} token accounting mismatch")
        found, hits = grade(row["output"], expected)
        require(found == expected == row["found"] and row["exact"] and hits == row["hits"],
                f"{mode} retrieval mismatch")
        outputs[mode] = dict(cached=cached, generated=row["generated"], hits=hits,
                             output_sha256=sha(row["output"].encode()),
                             reported_choices_sha256=recorded_hash(row["choices_sha256"]))
    require(result["same_output"] and result["same_choices"] and cold["output"] == retry["output"]
            and cold["choices_sha256"] == retry["choices_sha256"] and cold["generated"] == retry["generated"],
            "cold and cached replies differ")

    commit = result.get("commit")
    model = PureWindowsPath(result["model"]).name
    provenance = dict(reported_binary_sha256=recorded_hash(result["binary_sha256"]),
                      reported_commit=recorded_hash(commit, 40) if commit is not None else None,
                      pack_name=model if re.fullmatch(r"UD-[IQ0-9_]+(?:_XS|_XL)?-Q8(?:-v2)?\.spud", model) else None,
                      pack_name_sha256=sha(model.encode()), pack_sha256=None, ple_sha256=None, driver=None)
    record = dict(prompt_tokens=n, fixture_sha256=sha(request), request_sha256=digest(body),
                  prompt_utf8_sha256=sha(body["messages"][0]["content"].encode()),
                  answer_key_sha256=digest(expected), requested=requested(result.get("command")),
                  settings=config, **outputs)
    flags = record["requested"]
    if "profile_sha256" in result:
        require(flags and "--no-auto-tune" in result["command"] and not flags["no_profile"]
                and not flags["experts_mode"] and not flags["prefill_mode"], "profile replay used overrides")
        flags.update(experts_mode="profile", prefill_mode="profile",
                     profile_sha256=recorded_hash(result["profile_sha256"]))
    if flags:
        for key, actual in (("gpu_experts", "gpu_experts"), ("prefill_chunk", "prefill_tile"),
                            ("threads", "threads"), ("ple_queue_depth", "ple_queue_depth")):
            require(flags[key] is None or flags[key] == config[actual], f"{key} lock did not hold")
    log = results / f"{name}.log"
    settings = [json.loads(line[16:]) for line in log.read_text(encoding="utf8").splitlines()
                if line.startswith("Kernel settings ")] if log.exists() else []
    kernels = prompt_kernels((cold, retry), settings, result.get("command"))
    if kernels != "q8":  # snapshots from before the FP16 kernels have no such field
        record["prompt_kernels"] = kernels
    return provenance, log_settings(log, (cold, retry)), record


def build(fixtures, results, cases):
    require(cases, "at least one case is required")
    records = {}
    for name in cases:
        try:
            source, log, record = audit(fixtures, results, name)
        except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"{name} missing or invalid evidence ({exc})") from exc
        if records:
            require(source == provenance, f"{name} mixed source builds or models")
        provenance = source
        records[name] = dict(log=log, **record)
    return dict(schema=1, offline=True, retokenized=False, provenance=provenance, cases=records)


def compare(baseline, current):
    """Compare identity and replay evidence, separating configuration drift."""
    require(baseline["schema"] == current["schema"], "unexpected baseline schema")
    fields = ("request_sha256", "prompt_utf8_sha256", "answer_key_sha256", "prompt_tokens", "cold", "retry")
    changes = {}
    for name, new in current["cases"].items():
        old = baseline["cases"][name]
        require(all(old[k] == new[k] for k in fields), f"{name} request, answer or output differs")
        changes[name] = [k for k in ("fixture_sha256", "log", "requested", "settings", "prompt_kernels")
                         if old.get(k) != new.get(k)]
    return dict(replay_hashes_match=True, provenance_changed=baseline["provenance"] != current["provenance"],
                changed_fields=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--out", type=Path)
    action.add_argument("--check", type=Path)
    action.add_argument("--compare", type=Path)
    args = parser.parse_args()
    try:
        report = build(args.fixtures, args.results, args.cases)
        if args.check:
            require(report == json.loads(args.check.read_bytes()), "snapshot differs from archive")
            print(f"Verified {len(report['cases'])} offline cases")
            return
        if args.compare:
            report = compare(json.loads(args.compare.read_bytes()), report)
        text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out:
            args.out.write_bytes(text.encode())
        else:
            sys.stdout.write(text)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
