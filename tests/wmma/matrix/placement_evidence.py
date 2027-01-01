"""Export development evidence without host paths, prompts or profile contents."""
import json
from pathlib import Path
from statistics import median
import sys

from optimize import extract
from stats import save


NA = "N/A"


def placements(source):
    """One record per attempted placement, including early rejection."""
    logs = sorted(source.glob("scan*.log")) + sorted(source.glob("opt*/probe.log"))
    for log in logs:
        name = log.stem if log.parent == source else log.parent.name
        rows, selected = extract(log)
        direct = not rows
        if direct:
            rows, selected = extract(log, "DIRECT")
        for row in rows:
            samples = row.get("samples", [])
            scans = [row.get(k, {}) for k in ("before", "scan", "after")]
            h = row if direct else row["health"]
            opts = row.get("settings", {})
            if not direct and h.get("scans"):
                scans = (h["scans"]+[{},{}])[:3]
            amount = opts.get("gpu_mib") if direct else h["gpu_experts"]
            pick = (selected or {}).get("gpu_mib" if direct else "experts")
            good = row["ok" if direct else "valid"]
            rates = [s["min_gb_s"] for s in scans if s]
            result = dict(
                run=name, ctx=opts.get("ctx") if direct else row["ctx"],
                mode=row.get("mode", "off"), unit="MiB" if direct else "experts", value=amount,
                healthy=good, selected=good and amount == pick,
                rejection=h.get("rejected") or NA, shortfall=row.get("shortfall", NA),
                load_s=h.get("load_s", NA), elapsed_s=row.get("elapsed_s", NA),
                reference_gb_s=scans[0].get("reference_gb_s", NA) if direct else row["reference_gb_s"],
                min_gb_s=min(rates, default=NA) if direct else h.get("min_gpu_gb_s") or NA,
                slow_bytes=max((s["slow_bytes"] for s in scans if s), default=NA)
                if direct else h["slow_bytes"],
                min_dxgi_margin_mib=h.get("min_dxgi_margin_mib", NA),
                turns=len(samples), score_s=row.get("score_s", NA),
            )
            for phase in ("pressure_before","pressure_loaded"):
                for key in ("dxgi_budget","dxgi_used","hip_free"):
                    result[phase+"_"+key] = (row.get(phase) or {}).get(key,NA)
            result["next"] = row.get("next") or NA
            result["unit_bytes"] = row.get("unit",NA)
            for name_i, scan in zip(("load", "warm", "end"), scans):
                for key in ("min_gb_s", "median_gb_s", "bytes", "elapsed_ms", "slow_bytes"):
                    result[name_i+"_"+key] = scan.get(key, NA)
            for key in ("prompt", "generated", "tokens_sha256"):
                result[key] = samples[0][key] if samples else NA
            for key in ("prefill_tps", "decode_tps", "ttft_s", "p95_ms"):
                result[key] = median(s[key] for s in samples) if samples and key in samples[0] else NA
            for key in ("proposed","accepted","verified_rows"):
                result["mtp_"+key]=samples[0].get("mtp",{}).get(key,NA) if samples and row.get("mode")=="mtp-2" else NA
            yield result


def replays(source, output, label):
    rows = [json.loads(line.split(" ", 1)[1]) for line in source.read_text(encoding="utf8").splitlines()
            if line.startswith(label+" ")]
    if not rows or "0 failed" not in source.read_text(encoding="utf8"):
        raise ValueError(f"incomplete replay {source}")
    for key in (("digest", "rows", "vocab") if label == "PAIR_REPLAY" else
                ("routes", "logits", "route_count", "logit_count")):
        if len({r[key] for r in rows}) != 1:
            raise ValueError(f"replay drift {source} / {key}")
    save(output, rows)


def fallbacks(source):
    for folder in sorted(source.iterdir()):
        if not folder.is_dir() or not (folder/"plan.json").exists():
            continue
        if folder.name.startswith("gate-") and not (folder/"quick/gate.json").is_file():
            log=folder/"quick.log"
            if not log.exists() or "live expert count mismatch" not in log.read_text(encoding="utf8"):
                continue
            plan=json.loads((folder/"plan.json").read_bytes())
            worker=next((folder/"quick").rglob("worker.log"))
            for step in worker.read_text(encoding="utf8",errors="replace").splitlines():
                if not step.startswith("Startup bandwidth "):
                    continue
                data=json.loads(step.removeprefix("Startup bandwidth "))
                yield dict(run=folder.name,binary=plan["exe"],profile=plan["profile"],
                           gate_reference=plan["reference"],experts=data["gpu_experts"],
                           tile=data["prefill_tile"],slow=data["slow_regions"],
                           minimum=data["min_gpu_gb_s"],**data["gb_s"],
                           excluded="live expert count mismatch")


if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    save(output/"placement.csv", list(placements(source)))
    failures=list(fallbacks(source))
    if failures:
        save(output/"placement_fallback.csv",failures)
    replays(source/"ncreplayC.log", output/"pair_replay.csv", "PAIR_REPLAY")
    replays(source/"placement-H.log", output/"placement_replay.csv", "PLACEMENT")
