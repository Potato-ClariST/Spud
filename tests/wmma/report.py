"""Summarize replay folders. Only explicitly paired, matching runs enter the paired statistics."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess

from replay import digest, holdout, load, save, sha, timing

TASKS = ("warm", "story", "math", "code", "2k", "8k", "inventory", "rust", "holdout")
PRIMARY = ("prefill_tps", "decode_tps", "ttft_s")
METRICS = PRIMARY + ("wall_s", "p50_ms", "p95_ms", "p99_ms")
MEASURES = METRICS + ("engine_decode_tps", "input_sha256", "tokens_sha256", "request_sha256",
                      "start_unix", "generated", "prompt", "finish", "cached", "output_limit")


def values(data, *keys):
    return {k: data.get(k) for k in keys}


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "N/A" if row.get(k) in (None, "") else row[k] for k in keys})


def classify(log):
    if "optimizer fallback" in log:
        return "fallback"
    if re.search("out of memory|hipErrorOutOfMemory|allocation failed", log, re.I):
        return "oom"
    if re.search(r"DXGI margin fell to \d+ MiB, need \d+\s+Error: Spud trial failed", log):
        return "insufficient DXGI margin"
    if "Error: no valid matching profile" in log:
        return "missing profile"
    if re.search(r"native \(IQ\) pack: it needs|not supported|unsupported|unknown model architecture", log, re.I):
        return "unsupported"
    return "failed"


def delivered(r, engine, family, events):
    """Keep EOS in usage and the output hash. Exclude it from delivery rates."""
    count = r["generated"]
    times = {int(i): dt for i, dt in r["arrivals"].items()}
    terminal = {"Qwen4": (248044, 248046), "Dense": (200001, 200008), "NemoChonk": (2,)}
    if count and r["finish"] == "stop":
        if engine == "strata" and r["ids"][-1] in terminal[family]:
            times.pop(count, None)
            count -= 1
        elif engine == "spud" and (family != "Qwen4" or events) and count not in times:
            # Both Spud parsers break before the progress event on a terminal ID.
            count -= 1
        elif engine == "spud" and family == "Qwen4" and not events:
            return dict(delivered=None, decode_tps=None, ttft_s=times.get(1))
    out = timing(times, count, r["wall_s"])
    return dict(delivered=count, **values(out, "decode_tps", "ttft_s", "p50_ms", "p95_ms", "p99_ms"))


def evidence(row, r, log):
    """Keep engine-specific counters separate. Never infer drafting from speed."""
    cmd = row["mode"]
    if row["engine"] == "strata":
        info = re.search(r"^INFO (.*)$", log, re.M)
        if info:
            fields = dict(re.findall(r"(\w+)=([^\s]+)", info[1]))
            for key in ("backend", "blocks", "kv_resident", "expert_slots", "experts", "expert_cache_mib",
                        "spec", "mtp_max", "lookup", "arena_mib", "pool_workers", "pcie_frac", "chunk"):
                if key in fields:
                    row["info_"+key] = fields[key]
            if fields.get("kv") or fields.get("kv_global"):
                row["kv_k"] = row["kv_v"] = fields.get("kv", fields.get("kv_global"))
        if ready := re.search(r"^READY (\d+)", log, re.M):
            row["ctx"] = int(ready[1])
        if kv := re.search(r"KV cache type: (\w+)", log):
            row["kv_k"] = row["kv_v"] = kv[1]
        if dense := re.search(r"\[glimmer\] ready: .*?chunk=(\d+) .*?draft=(\d+).*?suffix=(\d+)", log):
            row.update(tile=int(dense[1]), draft_enabled=int(dense[2]), suffix_enabled=int(dense[3]))
        if opened := re.search(r"GGUF opened: (\d+) blocks \((\d+) MoE", log):
            row.update(loaded_blocks=int(opened[1]), moe_blocks=int(opened[2]))
        if pool := re.search(r"POOL (\d+) exact-size hot slots \+ (\d+) scratch", log):
            row.update(hot_slots=int(pool[1]), scratch_slots=int(pool[2]))
        f = r["done"].split()
        row["done6"], row["done7"] = int(f[6]), int(f[7])
        if row["family"] == "NemoChonk":
            row["mode"] = "dmtp5" if "DMTP-5 loaded:" in log else (
                "off" if "speculative decode off" in log else "auto")
            # A Nano worker can load the companion but skip speculation on
            # sampled requests. Match each statistic to this specific reply.
            records = re.findall(
                r"MTP_STATS used=(\d+) accepted=(\d+) drafted=(\d+) cycles=(\d+) emitted=(\d+)"
                r"(?:\r?\n\[ncx\] spec: pred \d+/\d+ accepted, lookup (\d+)/(\d+) accepted, (\d+) tokens)?",
                log)
            matched = [item for item in records if int(item[1]) == row["done6"]
                       and int(item[2]) == row["done7"] and int(item[4]) == row["delivered"]]
            if len(matched) == 1:
                used, _, _, cycles, emitted, got, trials, total = matched[0]
                row.update(mtp_used=int(used), rounds=int(cycles), emitted=int(emitted),
                           delivered_per_round=int(emitted)/int(cycles) if int(cycles) else None)
                if total and int(total) == row["generated"]:
                    row.update(lookup_accepted=int(got), lookup_proposed=int(trials))
        elif row["family"] == "Dense":
            row["mode"] = "draft+suffix" if "draft=1(" in log and "suffix=1" in log else (
                "dflash2" if "draft=1(" in log else "off" if "draft=0(" in log and "suffix=0" in log else "unknown")
        else:
            row["mode"] = "dflash2" if "DFlash2 drafter on" in log else (
                "mtp+suffix" if "draft layer loaded" in log else
                "off" if "mtp_max=0 lookup=0" in log else "unknown")
            if len(f) > 10:
                row["cache_hits"], row["cache_lookups"] = int(f[9]), int(f[10])
            row["vocab_warning"] = "cannot open" in log and "draft_vocab.bin" in log
        if row["mode"] == "off" and row["done7"] == 0:
            row["verified"] = "off"
        elif row["done7"] > 0 and row["mode"] not in ("unknown", "auto", "off"):
            row["verified"] = "nonzero counters"
        else:
            row["verified"] = "unconfirmed"
        if row["family"] != "NemoChonk" or row["done7"]:
            row.update(accepted=row["done6"], proposed=row["done7"])
        if "--draft " in cmd and row["mode"] in ("off", "mtp+suffix"):
            row["verified"] = "fallback"
    elif row["engine"] == "llama":
        t = r["timings"]
        row["mode"] = cmd.split("--spec-type ")[-1].split()[0] if "--spec-type" in cmd else "default"
        row.update(accepted=t.get("draft_n_accepted"), proposed=t.get("draft_n"))
        row["verified"] = "nonzero counters" if t.get("draft_n") else "unconfirmed"
    else:
        m = r["worker"]
        mode = m["speculation"]
        row.update(mode=mode, engine_ttft_s=m["ttft_s"], profile=r.get("profile_key"))
        row.update(values(m, "tile", "gpu_experts", "gpu_allocated", "peak_dxgi", "peak_working_set",
                          "mapped_bytes", "prefill_ple_wait_s", "prefill_promotion_bytes", "decode_promotions",
                          "decode_promotion_gb_per_tok", "decode_mapped_gb_per_tok", "load_s", "draft_gpu",
                          "gpu_sampling", "device_routing", "kv_k", "kv_v", "ctx", "borrowed_slots",
                          "prefill_staged_bytes", "decode_staged_bytes", "prefill_weight_bytes"))
        startup = re.findall(r"(?m)^(?:NemoChonk|Dense) startup (\{.*\})$", log)
        if startup:
            s = json.loads(startup[-1])
            row.update(values(s, "load_s", "gpu_allocated", "vram_experts", "host_reserved"))
            row.update(scratch=s["overhead"]["scratch"], kv_bytes=s["overhead"]["kv"],
                       target_vram=s["weights"]["vram"], target_mapped=s["weights"]["mapped"],
                       draft_gpu=s.get("draft_gpu", s.get("draft_reserved")))
        if "peaks" in m:
            row.update(peak_dxgi=m["peaks"].get("dxgi_local"),
                       peak_working_set=m["peaks"].get("process_peak_working_set"))
        if "prefill_tile" in m:
            row.update(tile=m["prefill_tile"], ple_queue_depth=m["ple_queue_depth"],
                       prefill_weight_bytes=(m.get("prefill_stream") or {}).get("weight_bytes"),
                       prefill_copies=(m.get("prefill_stream") or {}).get("copies"),
                       mapped_logical_gb_s=(m.get("mapped_read") or {}).get("decode_logical_gb_s"),
                       sse_send_s=m.get("sse_send_s"), stop_rollback=m.get("stop_rollback"))
        if "prefill_hits" in m:
            p = m["prefill_hits"]
            row.update(prefill_vram_hits=p["vram"], prefill_mapped_hits=p["mapped"],
                       prefill_pageable_hits=p["pageable"],
                       prefill_hit_rate=p["vram"]/sum(p.values()) if sum(p.values()) else None)
        if "decode_hits" in m:
            hits = m["decode_hits"]
            row.update(cache_hits=hits["vram"], cache_lookups=sum(hits.values()),
                       mapped_hits=hits["mapped"], pageable_hits=hits["pageable"])
        lookup = m.get("lookup", {})
        if mode.startswith("mtp") or mode == "companion":
            spec = m.get("mtp", {})
        elif mode == "dflash2":
            spec = m.get("dflash2") or lookup.get("flash", {})
        else:
            spec = lookup
        accepted = spec.get("accepted", lookup.get("accepted"))
        proposed = spec.get("proposed", lookup.get("proposed"))
        rounds = spec.get("rounds", spec.get("steps"))
        if isinstance(accepted, list):
            if row["family"] == "Qwen4":
                rounds = sum(accepted)
                accepted = sum(i*n for i, n in enumerate(accepted)) + spec.get("extra_accepted", 0)
            else:
                accepted = sum(accepted)
        if isinstance(proposed, list):
            proposed = sum(proposed)
        row.update(accepted=accepted, proposed=proposed, rounds=rounds, verified_rows=spec.get("verified_rows"),
                   draft_s=spec.get("proposal_s", spec.get("draft_s")),
                   verify_s=spec.get("verification_s", spec.get("verify_s")), rollback_s=spec.get("rollback_s"),
                   window_histogram=spec.get("widths", spec.get("planned_rows")),
                   verify_passes=spec.get("verify_passes"), adaptive=spec.get("adaptive_window"),
                   catchup_s=spec.get("catchup_s"),
                   refresh_s=spec.get("refresh_s"), copy_verify_s=spec.get("copy_verify_s"),
                   passes_by_width=spec.get("passes_by_width"), verify_s_by_width=spec.get("verify_s_by_width"),
                   mapped_bytes_by_width=spec.get("mapped_bytes_by_width"),
                   delivered_per_round=row["delivered"]/rounds if rounds and row["delivered"] else None)
        row["verified"] = "off" if mode == "off" else "nonzero counters" if proposed else "unconfirmed"
        if r.get("mode_error") and mode == "off":
            row["verified"] = "fallback"
    if row.get("proposed") and row.get("accepted") is not None:
        row["acceptance"] = row["accepted"]/row["proposed"]
    if row.get("cache_lookups"):
        row["cache_hit_rate"] = row["cache_hits"]/row["cache_lookups"]


@lru_cache(maxsize=16)
def expected_answers(round_id):
    return holdout.archive(round_id)[1]


@lru_cache(maxsize=8)
def file_digest(path, size, modified):
    return sha(path)


def check_holdout(folder, info, r, decoder):
    if "score" in r:
        return r["score"]
    if not decoder or "ids" not in r:
        return {}
    expected = expected_answers(info["round"])
    payload = dict(request=holdout.request("Return only the number four.", 128), replies=[r["ids"]])
    # Only reuse the score. Timing and runtime evidence always come from the raw run.
    model = Path(info["model"]).resolve()
    stat = model.stat()
    exe = decoder.stat()
    identity = [str(model), stat.st_size, stat.st_mtime_ns, expected, payload["request"],
                digest(r["ids"]), file_digest(decoder, exe.st_size, exe.st_mtime_ns),
                sha(holdout.__file__)]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = folder.parent/"derived-scores"/(key+".json")
    if cache.exists():
        return load(cache)
    answer, = json.loads(subprocess.check_output([decoder, info["model"]], input=json.dumps(payload).encode()))
    result = holdout.grade(answer, expected)
    cache.parent.mkdir(exist_ok=True)
    save(cache, result)
    return result


def dispatch(info, log):
    calls = re.findall(r'WMMA trial dispatch (draft|verify) "([^"]+)"', log)
    actual = {role for role, _ in calls}
    role = info["window_fp8"]
    required = {"draft", "verify"} if role == "both" else {role}
    probe = info.get("code_probe")
    def matches(kernel):
        if not probe or probe == "legacy":
            return bool(re.fullmatch(r"window_e4_\d+", kernel))
        if probe == "ds":
            return kernel == "code_ds_4" or bool(re.fullmatch(r"code_i8_(?!4$)\d+", kernel))
        return bool(re.fullmatch("code_" + re.escape(probe) + r"_\d+", kernel))
    return dict(window_fp8=role, observed_dispatch=",".join(sorted(actual)), code_probe=probe,
                dispatch_kernels=",".join(sorted({k for _, k in calls})),
                dispatch_confirmed=actual == required and all(matches(k) for _, k in calls))


def collect(folder, decoder):
    info = load(folder/"run.json")
    engine = info.get("engine", "strata")
    paths = [folder/f for f in ("worker.log", "protocol.log", "live/worker.log", "error.txt", "tune.log", "show.log")]
    log = "\n".join(p.read_text(encoding="utf8", errors="replace") for p in paths if p.exists())
    base = dict(run=folder.name, engine=engine, model=Path(info["model"]).name, family=info["family"],
                recorder_sha256=info.get("recorder_sha256"), cli_sha256=info.get("cli_sha256"),
                exe_sha256=info["exe_sha256"], **values(info, "pair", "side", "variant", "comparison"))
    if (folder/"startup.json").exists():
        base.update(load(folder/"startup.json"))
    if info.get("window_fp8"):
        base.update(dispatch(info, log))
    base.update(short_iq3=info.get("short_iq3", False), token_events=info.get("token_events", False))
    if (folder/"elapsed.json").exists():
        base["session_s"] = load(folder/"elapsed.json")["seconds"]
    if (folder/"tune-time.json").exists():
        base["tune_s"] = load(folder/"tune-time.json")["elapsed_s"]
    sensors = folder/"sensors.jsonl"
    series = [json.loads(x) for x in sensors.read_text().splitlines() if x] if sensors.exists() else []
    transfers = re.findall(r"PCIe during the prefill: ([\d.]+) GiB .*? = ([\d.]+) GiB/s .*?, (\d+) expert copies", log)
    measured = [name for name in TASKS[1:] if (folder/(name+".json")).exists()]
    if (folder/"error.txt").exists():
        stopped = folder/"stop.json"
        detail = load(stopped).get("reason") if stopped.exists() else None
        yield dict(base, task="session", status=classify(log), interrupted=detail)
    for name in TASKS:
        path = folder/(name+".json")
        if not path.exists():
            continue
        r = load(path)
        row = dict(base, task=name, mode=" ".join(info["cmd"]), **values(r, *MEASURES))
        row.update(delivered(r, engine, info["family"], info.get("token_events")))
        evidence(row, r, log)
        if engine == "strata" and name in measured and len(transfers) == len(measured):
            gib, rate, copies = transfers[measured.index(name)]
            row.update(engine_pcie_gib=float(gib), engine_pcie_gib_s=float(rate), prefill_copies=int(copies))
        errors = list(r["exclusions"])
        if row.get("dispatch_confirmed") is False:
            errors.append("unconfirmed dispatch")
        if name == "rust" and engine == "spud" and not r.get("answer", "").strip():
            errors.append("empty answer")
        if name == "holdout":
            score = check_holdout(folder, info, r, decoder)
            row.update(score)
            if not score.get("exact") or row["prompt"] <= 65536:
                errors.append("unverified holdout")
        if row["verified"] == "fallback":
            errors.append("fallback")
        row["status"] = ", ".join(errors) if errors else "recorded"
        obs = [s for s in series if r["start_unix"] <= s["unix"] <= r["start_unix"]+r["wall_s"]]
        row["sensor_n"] = len(obs)
        for key in ("sclk_mhz", "mclk_mhz", "power", "temp", "mem_used", "util", "pcie_width"):
            a = [s[key] for s in obs if s.get(key) is not None]
            if key == "util":
                # Some ADL samples return 65535 during state changes.
                # Retain the raw series and count invalid percentages.
                row["invalid_util_samples"] = sum(not 0 <= x <= 100 for x in a)
                a = [x for x in a if 0 <= x <= 100]
            if a:
                row[key+"_min"] = min(a)
                row[key+"_max"] = max(a)
                row[key+"_median"] = statistics.median(a)
        yield row


def paired(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r.get("pair") is None or r["task"] in ("warm", "session"):
            continue
        comparisons = [(r.get("comparison") or "Auto", "ab")]
        if not r.get("comparison"):
            if r["family"] == "NemoChonk":
                comparisons.append(("Spud N-gram / tlwu Q8", "bd"))
            else:
                comparisons.extend((("Strata DFlash-2 / Spud Auto", "cb"), ("DFlash-2", "cd")))
        for label, members in comparisons:
            if r["side"] not in members:
                continue
            key = label, r["variant"], r["task"]
            slot = (r["pair"], "ab"[members.index(r["side"])])
            if slot in groups[key]:
                raise ValueError(f"duplicate pair {key} {slot}")
            groups[key][slot] = r
    for (comparison, variant, task), group in groups.items():
        if len({slot[1] for slot in group}) < 2:
            continue
        pairs = []
        for i in sorted({slot[0] for slot in group}):
            a, b = [group.get((i, s)) for s in "ab"]
            if not a or not b or any(x["status"] != "recorded" for x in (a, b)):
                continue
            if any(a[k] != b[k] or not a[k] for k in ("input_sha256", "request_sha256", "prompt", "output_limit")):
                continue
            if (a["start_unix"] < b["start_unix"]) != bool(i % 2):
                continue
            pairs.append((a, b))
        for metric in METRICS:
            valid = [(a, b) for a, b in pairs if a.get(metric) and b.get(metric)]
            result = dict(comparison=comparison, variant=variant, task=task, metric=metric, n=len(valid),
                          decision="未能分辨")
            if not valid:
                yield result
                continue
            av, bv = [[p[j][metric] for p in valid] for j in (0, 1)]
            for side, data in (("a", av), ("b", bv)):
                result.update({side+"_median": statistics.median(data), side+"_min": min(data), side+"_max": max(data),
                               side+"_cv_pct": statistics.stdev(data)/statistics.mean(data)*100 if len(data)>1 else None})
            diff = [b-a for a, b in zip(av, bv)]
            pct = [d/a*100 for d, a in zip(diff, av)]
            result.update(pair_ids=json.dumps([a["pair"] for a, _ in valid]), delta=json.dumps(diff),
                          runs=json.dumps([[a["run"], b["run"]] for a, b in valid]),
                          delivered=json.dumps([[a["delivered"], b["delivered"]] for a, b in valid]),
                          delta_pct=json.dumps(pct), median_delta=statistics.median(diff),
                          median_delta_pct=statistics.median(pct))
            if len(valid) >= 3:
                consistent = min(diff) > 0 or max(diff) < 0
                initial_sign = min(diff[:3]) > 0 or max(diff[:3]) < 0
                result["extend"] = not initial_sign or abs(statistics.median(pct[:3])) < 3
                confirmed = all(x["verified"] in ("nonzero counters", "off") for p in valid for x in p)
                stable = all(len({(p[j]["exe_sha256"], p[j]["mode"], p[j].get("profile")) for p in valid}) == 1
                             for j in (0, 1))
                balanced = {a["pair"] % 2 for a, b in valid} == {0, 1}
                if (consistent and confirmed and stable and balanced and (not result["extend"] or len(valid) >= 5)
                        and abs(result["median_delta_pct"]) > max(result["a_cv_pct"], result["b_cv_pct"])):
                    higher = metric in ("prefill_tps", "decode_tps")
                    result["decision"] = "B" if (min(diff) > 0) == higher else "A"
            yield result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--decoder", type=Path)
    args = ap.parse_args()
    rows = []
    ledger = args.root/"exclusions.json"
    exclusions = load(ledger) if ledger.exists() else {}
    for path in sorted(args.root.glob("*/run.json")):
        if (path.parent/"elapsed.json").exists():
            for row in collect(path.parent, args.decoder):
                if row["run"] in exclusions:
                    row["original_pair"] = row.get("pair")
                    row["pair"] = None
                    row["status"] += ", " + exclusions[row["run"]]
                rows.append(row)
    rows.sort(key=lambda x: (x.get("start_unix", 0), x["run"]))
    write(args.root/"measurements.csv", rows)
    write(args.root/"pairs.csv", list(paired(rows)))
    print(len(rows), "rows", len(set(r["run"] for r in rows)), "sessions")


if __name__ == "__main__":
    main()
