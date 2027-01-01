"""Isolated placement search on the real worker. Never publish a profile."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(log, label="OPTIMIZER"):
    records = []
    chosen = None
    for line in log.read_text(encoding="utf8").splitlines():
        if line.startswith(label+" "):
            records.append(json.loads(line.split(" ", 1)[1]))
        if line.startswith("SELECTION "):
            if chosen is not None:
                raise ValueError("duplicate decision")
            chosen = json.loads(line.split(" ", 1)[1])
    return records, chosen


def positive(v):
    return isinstance(v, (float, int)) and math.isfinite(v) and v > 0


def digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def follow(records, bounds, direct):
    """Replay the exact feedback path, including failed placements."""
    low, high = bounds
    expected = high
    visited = []
    for row in records:
        actual = row["settings"]["gpu_mib"] if direct else row["health"]["gpu_experts"]
        ok = row["ok"] if direct else row["valid"]
        if actual != expected or actual in visited or not low <= actual <= high:
            raise ValueError("invalid adaptive probe")
        if ok:
            p = row["pressure_loaded"]
            if min(p["hip_free"], p["dxgi_budget"]-p["dxgi_used"]) < 512 << 20:
                raise ValueError("missing device margin")
            if not direct and len(row["health"]["scans"]) != 3:
                raise ValueError("incomplete scans")
        else:
            high = actual-1
        visited.append(actual)
        expected = row["next"]
    if expected is not None or len(visited) > 5:
        raise ValueError("truncated search")
    return visited


def selection(records, chosen, ctx, counts, mode="off"):
    """Require completed checks, stable output and a measured local winner."""
    valid = {}
    seen = []
    digests = set()
    for row in records:
        h = row["health"]
        n = h["gpu_experts"]
        seen.append(n)
        if row.get("mode","off") != mode or row["ctx"] != ctx or seen != counts[:len(seen)]:
            raise ValueError("wrong context or order")
        if not row["valid"]:
            continue
        if (h["rejected"] or h["slow_bytes"] or not positive(h["min_gpu_gb_s"])
                or not positive(row["reference_gb_s"]) or h["min_gpu_gb_s"] < .25 * row["reference_gb_s"]
                or row["min_margin_mib"] < 512
                or h["min_dxgi_margin_mib"] < row["min_margin_mib"]
                or len(row["samples"]) != 3):
            raise ValueError("missing or displaced allocations")
        for m in row["samples"]:
            if (m["gpu_experts"] != n or m["ctx"] != ctx or m["cached"] != 0
                    or m["speculation"] != mode or m["generated"] != 64 or not positive(m["decode_tps"])
                    or not digest(m["tokens_sha256"])):
                raise ValueError("unexpected development turn")
            if m.get("min_dxgi_margin",0)<row["min_margin_mib"]<<20:
                raise ValueError("low development margin")
            if mode=="mtp-2" and not all(positive(m.get("mtp",{}).get(k)) for k in ("proposed","verified_rows")):
                raise ValueError("MTP verification missing")
            digests.add(m["tokens_sha256"])
        valid[n] = median(m["decode_tps"] for m in row["samples"])
    if seen != counts and (not records or not records[-1]["health"]["slow_bytes"]):
        raise ValueError("incomplete search")
    if len(digests) != 1 or not valid or not chosen or chosen["ctx"] != ctx:
        raise ValueError("no consistent healthy candidate")
    n = max(valid, key=valid.get)
    if chosen.get("mode","off")!=mode or n != chosen["experts"] or valid[n] != chosen["median_decode_tps"]:
        raise ValueError("selection drift")
    return chosen


def direct_selection(records, chosen, ctx, counts, tile, ngram, adaptive=False):
    healthy = []
    digests = set()
    for i, row in enumerate(records):
        settings = row["settings"]
        if (i >= len(counts) or settings["gpu_mib"] != counts[i] or settings["ctx"] != ctx
                or settings["prefill_chunk"] != tile or settings["kv_v"] != "q8"
                or settings["ngram"] != ngram or row["mode"] != ("ngram" if ngram else "off")):
            raise ValueError("direct search settings")
        if not row["ok"]:
            if (not adaptive and i != len(records)-1) or not row.get("rejected"):
                raise ValueError("unexplained early stop")
            continue
        if (row.get("rejected") or row.get("shortfall") or len(row["samples"]) != 3
                or row["min_dxgi_margin_mib"] < 512 or not positive(row["gpu_allocated"])):
            raise ValueError("incomplete direct scan")
        for phase in ("before", "scan", "after"):
            scan = row[phase]
            if (scan["slow_bytes"] or not positive(scan["bytes"])
                    or not positive(scan["reference_gb_s"]) or not positive(scan["min_gb_s"])
                    or scan["min_gb_s"] < .25 * scan["reference_gb_s"]):
                raise ValueError("unhealthy direct scan")
        for m in row["samples"]:
            if (m["cached"] or m["generated"] != 192 or not digest(m["tokens_sha256"])
                    or not positive(m["prefill_tps"]) or not positive(m["decode_tps"])):
                raise ValueError("direct sample")
            digests.add((m["prompt"], m["tokens_sha256"]))
        # Cross-check the direct worker's 32K/1K scoring and low-memory tiebreak.
        pp, dec = (median(m[k] for m in row["samples"]) for k in ("prefill_tps", "decode_tps"))
        if not math.isclose(row["score_s"], 32768 / pp + 1024 / dec, rel_tol=1e-12):
            raise ValueError("direct score drift")
        healthy.append(row)
    if (not healthy or len(digests) != 1
            or (len(records) < len(counts) and records[-1]["ok"])):
        raise ValueError("incomplete direct search")
    limit = min(r["score_s"] for r in healthy) * 1.015
    best = min((r for r in healthy if r["score_s"] <= limit), key=lambda r: r["gpu_allocated"])
    if chosen != best["settings"]:
        raise ValueError("unverified direct selection")
    return chosen


def main(a):
    if not a.counts or sorted(set(a.counts)) != a.counts or min(a.counts) < 0:
        raise ValueError("provide increasing expert counts")
    if a.ngram and not a.tile:
        raise ValueError("N-gram requires a direct worker")
    a.output.mkdir(parents=True)
    profile = a.output.resolve() / "private"
    profile.mkdir()
    source = a.case / "plan.json"
    direct = a.tile is not None
    options = dict(SPUD_MATRIX_CASE=str(a.case.resolve()), SPUD_MATRIX_COUNTS=json.dumps(a.counts),
                   SPUD_MATRIX_CTX=str(a.ctx), SPUD_BENCH_TOKEN_EVENTS="1",
                   SPUD_BENCH_MATRIX=a.matrix, LOCALAPPDATA=str(profile))
    if a.weights or a.mtp:
        if direct:
            raise ValueError("supply the direct plan itself")
        derived = json.loads(source.read_bytes())
        cmd = derived["command"]
        if a.weights:
            cmd[cmd.index("--model")+1] = str(a.weights.resolve(strict=True))
        if a.mtp:
            cmd[cmd.index("--no-mtp")]="--mtp-2"
            for k in ("--kv-k","--kv-v"):
                cmd[cmd.index(k)+1]="q8"
            cmd.extend(["--window-cache=true","--replay-delta=true"])
            if a.prefill_loan:
                if any(k.startswith("--prefill-loan") for k in cmd):
                    raise ValueError("conflicting prefill loan setting")
                if any(k in cmd for k in ("--mtp-vocab","--paired-mmq","--indexed-mmq","--split-mmq")):
                    raise ValueError("conflicting verifier profile")
                cmd.extend(["--prefill-loan=true","--paired-mmq","--mtp-vocab","adaptive"])
        private = profile / "input"
        private.mkdir()
        source = private / "plan.json"
        source.write_text(json.dumps({"command":cmd}), encoding="utf8")
        options["SPUD_MATRIX_CASE"] = str(private)
    if a.step:
        if a.step <= 0 or len(a.counts) != 2:
            raise ValueError("adaptive search needs [lower, upper] and a positive step")
        options["SPUD_MATRIX_STEP"] = str(a.step)
    if direct:
        if a.packed:
            raise ValueError("direct workers require Q8 KV")
        case = json.loads(source.read_text(encoding="utf8"))["case"]
        cmd = ["spud","serve","--model",case["model"],"--no-profile",
               "--ctx",str(a.ctx),"--prefill-chunk",str(a.tile),
               "--ngram" if a.ngram else "--no-mtp"]
        options["SPUD_MATRIX_DIRECT"] = json.dumps(cmd)
    elif a.packed:
        options["SPUD_MATRIX_PACKED"] = "1"
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("SPUD_")}
    env.update(options)
    test = "matrix_direct_optimizer" if direct else "matrix_isolated_optimizer"
    cmd = [str(a.probe.resolve()), test, "--ignored", "--nocapture", "--test-threads=1"]
    case = json.loads(source.read_text(encoding="utf8"))
    model = Path(case["case"]["model"] if direct else case["command"][case["command"].index("--model")+1])
    identity = dict(case=sha(source), probe=sha(a.probe), matrix=a.matrix, ctx=a.ctx,
                    packed=a.packed, ngram=a.ngram, tile=a.tile, size=model.stat().st_size,
                    mtime_ns=model.stat().st_mtime_ns)
    counts = a.counts
    if a.reuse:
        old = json.loads((a.reuse/"manifest.json").read_text(encoding="utf8"))
        saved = (a.reuse/"candidate.json")
        if old["identity"] != identity or old["decision"] != sha(saved) or not a.step:
            raise ValueError("incompatible placement hint")
        cap = json.loads(saved.read_text(encoding="utf8"))["gpu_mib" if direct else "experts"]
        if not counts[0] <= cap <= counts[1]:
            raise ValueError("hint outside limits")
        counts = [counts[0],cap] if cap > counts[0] else [cap]
        if len(counts) == 1:
            options.pop("SPUD_MATRIX_STEP")
            env.pop("SPUD_MATRIX_STEP")
        else:
            options["SPUD_MATRIX_HINT"] = env["SPUD_MATRIX_HINT"] = "1"
        env["SPUD_MATRIX_COUNTS"] = options["SPUD_MATRIX_COUNTS"] = json.dumps(counts)
    meta = dict(identity=identity, argv=sys.argv, cmd=cmd, env=options, probe=sha(a.probe),
                case=sha(source), script=sha(Path(__file__)), start=time.time())
    log = a.output / "probe.log"
    try:
        with log.open("xb") as f:
            meta["rc"] = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        records, chosen = extract(log, "DIRECT" if direct else "OPTIMIZER")
        (a.output/"observations.json").write_text(json.dumps(records, indent=2), encoding="utf8")
        if meta["rc"] or "1 passed" not in log.read_text(encoding="utf8"):
            raise RuntimeError("isolated optimizer failed, see probe.log")
        if sha(a.probe) != meta["probe"] or sha(source) != meta["case"]:
            raise ValueError("probe or plan changed")
        adaptive = "SPUD_MATRIX_STEP" in options
        if adaptive:
            counts = follow(records, counts, direct)
        if direct:
            result = direct_selection(records, chosen, a.ctx, counts, a.tile, a.ngram, adaptive)
        else:
            result = selection(records, chosen, a.ctx, counts, "mtp-2" if a.mtp else "off")
        (a.output/"candidate.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        meta["decision"] = sha(a.output/"candidate.json")
        print(result)
    finally:
        (a.output/"manifest.json").write_text(json.dumps(dict(meta,end=time.time()),indent=2), encoding="utf8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("probe","case","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--ctx", type=int, required=True)
    parser.add_argument("--counts", type=int, nargs="+", required=True)
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--tile", type=int, help="use a direct worker, counts are GPU budgets in MiB")
    parser.add_argument("--ngram", action="store_true")
    parser.add_argument("--prefill-loan",action="store_true",help="match a borrowing MTP prompt profile")
    parser.add_argument("--mtp",action="store_true",help="fixed Qwen4 MTP-2 with Q8 KV and verification checks")
    parser.add_argument("--matrix", default="economy,probe16,recent,read24")
    parser.add_argument("--step", type=int, help="feedback search from the upper bound with this resolution")
    parser.add_argument("--weights",type=Path,help="substitute a compatible Qwen4 pack in a private plan")
    parser.add_argument("--reuse", type=Path, help="revalidate an isolated decision as the starting limit")
    args=parser.parse_args()
    if args.prefill_loan and not args.mtp:
        parser.error("--prefill-loan needs an MTP placement")
    main(args)
