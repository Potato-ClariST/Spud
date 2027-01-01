"""Replay Qwen4 UD-IQ4_XS plan budgets using pack metadata and simulated memory only."""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import uuid

MIB = 1 << 20
FIXTURE = Path(__file__).resolve().parents[2] / "docs/results/hardware-plan-v0.1.0.csv"


@dataclass(frozen=True)
class Case:
    name: str
    gpu: int = 16384
    host: int = 32768
    cap: int | None = 12288
    headroom: int | None = None
    experts: int | None = 2401
    ctx: int = 262144
    tile: int = 4096
    value: str = "q8"
    draft: str = "mtp-2"
    dedicated: int = 0
    fits: bool = True
    legacy: dict | None = None

    @property
    def key(self):
        return "nvfp4" if self.value == "nvfp4" else "q8"


def cases():
    with FIXTURE.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gpu, host = int(row["simulate_gpu_mib"]), int(row["simulate_host_mib"])
            cap, head = row["gpu_mib_override"], row["host_headroom_override_mib"]
            yield Case("limits" if cap else f"auto-{gpu}-{host}", gpu, host,
                       int(cap) if cap else None, int(head) if head else None,
                       experts=None, fits=row["fits"] == "True", legacy=row)
    yield Case("fixed-4k")
    yield Case("fixed-8k", tile=8192)
    yield Case("q4-wide", value="q4", draft="mtp-5", ctx=131071)
    yield Case("nvfp4", value="nvfp4", ctx=32769)
    yield Case("tiny", ctx=3, draft="off", experts=0)
    yield Case("first-block", ctx=4)
    yield Case("lookup", ctx=4099, draft="ngram-5")
    yield Case("dedicated", dedicated=7)
    yield Case("gpu-short", cap=1024, fits=False)


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def check_audit(audit):
    deltas = audit["deltas"]
    require(audit["matches"] is True and audit["units"] == "bytes", "audit did not match")
    require({"gpu_required", "host_required", "index", "verify_states"} <= deltas.keys()
            and deltas.keys() == audit["totals"].keys()
            and all(type(n) is int and n == 0 for n in deltas.values()), "invalid audit deltas")
    require([layer["layer"] for layer in audit["layers"]] == list(range(40)), "invalid layers")


def check_resources(shared, placement):
    resources = shared["resources"]
    require(resources["scope"] == "placement_reservations" and resources["events_observed"] is False
            and shared["measured_peaks"] is False, "mislabelled reservation evidence")
    for side in ("gpu", "host"):
        charges = resources[side].values()
        require(all(type(n) is int and n >= 0 for n in charges)
                and sum(charges) == placement[side + "_required"], "resource charges do not reconcile")
    w = shared["workspace"]
    cursor = 0
    for name in ("working", "mtp_tail", "expert_staging", "routing", "quant"):
        span = w[name]
        require(span["offset"] == cursor and span["bytes"] >= 0, "scratch overlap or gap")
        cursor += span["bytes"]
    gpu_ring = w["expert_staging"]["bytes"]
    host_ring = placement["reserve"].get("host_staging", gpu_ring)
    require(cursor == resources["gpu"]["scratch"] == placement["reserve"]["gpu_scratch"]
            and gpu_ring == w["stage_slot_bytes"] * w["stage_slots"]
            and host_ring == resources["host"]["pinned_staging"]
            and 0 <= host_ring <= gpu_ring and bool(host_ring) == bool(gpu_ring),
            "wrong scratch or staging charge")
    split = placement.get("balance")
    loans = resources["balanced_loans"]
    if split is None:
        require(loans is None, "unexpected balanced loan capacity")
        return
    require(loans["extra_bytes"] == 0, "loan charged a second time")
    views = loans["views"]
    for name in ("kv", "index", "working", "quant"):
        v = views[name]
        require(0 <= v["protected_prefix"] <= v["tail_offset"]
                and v["tail_offset"] + v["alias_bytes_per_region"] <= v["region_bytes"]
                and v["regions"] * v["alias_bytes_per_region"] == loans["slot_bytes"] * v["slots"],
                "loan outside unprotected tail")
    require(views["kv"]["slots"] == split["kv_slots"] and views["index"]["slots"] == split["index_slots"]
            and views["working"]["slots"] + views["quant"]["slots"] == split["scratch_slots"],
            "borrowed slot mismatch")


def check_plan(c, report, code, baseline):
    b, p = report["budget"], report["placement"]
    require(b["readings"]["simulated"] is True, "expected a simulated budget")
    require(report["fits"] is c.fits and code == int(not c.fits), "wrong capacity outcome")
    total = c.gpu * MIB
    cap = c.cap * MIB if c.cap is not None else total - min(total // 10, 2048 * MIB)
    if baseline and c.legacy:
        cap = int(c.legacy["gpu_cap_bytes"])
        require(p["gpu_experts"] == int(c.legacy["gpu_experts"])
                and p["host_deficit"] == int(c.legacy["host_deficit_bytes"]), "v0.1.0 fixture drift")
    require(b["gpu_cap"] == cap and b["gpu_available"] == min(cap, total), "GPU cap drift")
    if c.legacy:
        require(b["host_available"] == int(c.legacy["host_available_bytes"]), "host cap drift")
    for side in ("gpu", "host"):
        deficit = max(0, p[side + "_required"] - b[side + "_available"])
        require(p[side + "_deficit"] == deficit, "incorrect capacity deficit")
    require((p["gpu_deficit"] == p["host_deficit"] == 0) == c.fits, "inconsistent deficits")
    require((report["ctx"], report["prefill_chunk"], report["threads"], report["kv_k"],
             report["kv_v"], report["speculation"]) == (c.ctx, c.tile, 8, c.key, c.value, c.draft),
            "locked settings changed")
    require(p["reserve"]["prefill_tile"] == min(c.tile, c.ctx), "wrong tile")
    if c.experts is not None:
        require(p["gpu_experts"] == c.experts, "locked experts changed")
    else:
        # This fixture has uniform triples. Do not accept arbitrary movement of the split.
        triple = report["weights"]["experts"] // 10240
        free = b["gpu_available"] - p["gpu_required"]
        require(p["gpu_expert_bytes"] == p["gpu_experts"] * triple and 0 <= free < triple,
                "unexpected automatic placement")
    if not baseline:
        explanation = report["explanation"]
        status = "passed" if c.fits else "failed"
        require(explanation["preflight"]["status"] == status and explanation["pack"]["directory"] == "validated"
                and explanation["kernels"]["decoder"]["status"] == "passed"
                and explanation["kernels"]["mtp"]["status"] == ("passed" if c.draft.startswith("mtp") else "not_selected")
                and explanation["hardware"] == "skipped_simulation" and explanation["capacity"]["fits"] is c.fits,
                "unexpected preflight outcome")
        require(explanation["payload"] == "not_verified" and explanation["performance"] == "not_measured"
                and explanation["quality"] == "not_evaluated", "simulation claimed runtime evidence")
        audit = report["memory_audit"]
        check_audit(audit)
        check_resources(audit["shared"], p)
        d = report["diagnostics"]
        require(d["schema"] == 1 and d["mode"] == "simulated" and d["units"] == "bytes"
                and d["profile_status"] == "skipped_simulation", "unexpected diagnostic provenance")
        require(d["gpu"]["available"] == b["gpu_available"] and d["gpu"]["cap"] == cap
                and d["gpu"]["cap_source"] == ("automatic" if c.cap is None else "user")
                and d["gpu"]["dxgi_available"] is None, "inconsistent GPU diagnostic")
        require(d["host"]["available"] == b["host_available"]
                and d["host"]["free"] == c.host * MIB
                and d["host"]["headroom"] == b["host_headroom"], "inconsistent host diagnostic")
        x = d["effective"]
        require(x["prefill_tile"] == p["reserve"]["prefill_tile"]
                and x["gpu_experts"] == p["gpu_experts"] and x["cpu_experts"] == p["cpu_experts"]
                and x["experts_source"] == ("planner" if c.experts is None else "fixed")
                and x["dedicated_experts"] == c.dedicated, "inconsistent effective placement")
        versions = {"off": 0, "mtp-2": 3, "mtp-5": 6, "ngram-5": 6}[c.draft]
        require(audit["verify_versions"] == versions and audit["dedicated_slots"] == c.dedicated,
                "unexpected verifier or replica allocation")
        index = (c.ctx // 4 + 1) * 512
        draft = c.ctx * 1088 + index if c.draft.startswith("mtp") else 0
        require(audit["totals"]["index"] == 10 * index and audit["totals"]["mtp_cache"] == draft,
                "wrong pooled index or Q8 draft cache")


def compare(c, new, old):
    p, expected = new["placement"], old["placement"].copy()
    if c.experts is None and new["budget"]["gpu_cap"] != old["budget"]["gpu_cap"]:
        change = p["gpu_expert_bytes"] - expected["gpu_expert_bytes"]
        expected["cpu_experts"] -= p["gpu_experts"] - expected["gpu_experts"]
        expected["gpu_experts"] = p["gpu_experts"]
        expected["gpu_expert_bytes"] += change
        expected["gpu_required"] += change
        expected["host_required"] -= change
        expected["host_deficit"] = max(0, expected["host_required"] - new["budget"]["host_available"])
    require(p == expected, "unexpected placement change")


def run(cli, model, c, environment, baseline=False, *, ple=None, matched=False):
    cmd = [cli, "plan", "--model", model, "--environment", environment, "--no-profile", "--json",
           "--simulate-gpu-mib", str(c.gpu), "--simulate-host-mib", str(c.host),
           "--ctx", str(c.ctx), "--threads", "8", "--prefill-chunk", str(c.tile),
           "--kv-k", c.key, "--kv-v", c.value, "--device-routing", "--stream-experts",
           "--fused-decode", "--packed-kv"]
    if ple is not None:
        cmd.extend(["--ple", ple])
    if not baseline:
        cmd.extend(["--audit-memory", "--explain"])
    if c.draft != "off":
        cmd.append("--" + c.draft)
    if c.dedicated:
        cmd.extend(["--balance-experts", "--dedicated-experts", str(c.dedicated)])
    for flag, value in [("--gpu-mib", c.cap), ("--host-headroom-mib", c.headroom),
                        ("--gpu-experts", c.experts)]:
        if value is not None:
            cmd.extend([flag, str(value)])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60)
    report = json.loads(proc.stdout)
    if matched:
        # Mixed K-quant expert sizes have a different split and capacity
        # boundary. Compare to that model's v2 plan, never to IQ4 prices.
        if c.dedicated:
            require(proc.returncode == 1 and report["fits"] is None
                    and report["explanation"]["preflight"]["reason"] ==
                    "balancing requires uniform UD expert triples", "mixed balancing should be refused")
            return report
        require(report.get("fits") in (True, False) and proc.returncode == int(not report["fits"]),
                "missing capacity result")
        check_audit(report["memory_audit"])
        check_resources(report["memory_audit"]["shared"], report["placement"])
    else:
        check_plan(c, report, proc.returncode, baseline)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--cli", "--model", "--out", "--baseline-cli"):
        parser.add_argument(flag, type=Path, required=flag != "--baseline-cli")
    parser.add_argument("--baseline-model", type=Path,
                        help="Original v1 pack for the frozen v0.1.0 executable only.")
    args = parser.parse_args()
    if bool(args.baseline_cli) != bool(args.baseline_model):
        parser.error("supply both --baseline-cli and --baseline-model for a historical comparison")
    environment = "p1-" + uuid.uuid4().hex
    rows = []
    for c in cases():
        try:
            report = run(args.cli, args.model, c, environment)
            p = report["placement"]
            row = dict(case=c.name, fits=c.fits, gpu_cap=report["budget"]["gpu_cap"],
                       gpu_experts=p["gpu_experts"], gpu_required=p["gpu_required"],
                       host_required=p["host_required"])
            if not c.fits:
                row.update(gpu_deficit=p["gpu_deficit"], host_deficit=p["host_deficit"])
            if args.baseline_cli:
                old = run(args.baseline_cli, args.baseline_model, c, environment, True)
                compare(c, report, old)
                if old["budget"]["gpu_cap"] != row["gpu_cap"]:
                    row.update(old_cap=old["budget"]["gpu_cap"], old_experts=old["placement"]["gpu_experts"])
            rows.append(row)
        except (OSError, subprocess.TimeoutExpired, KeyError, TypeError, ValueError) as exc:
            message = str(exc) if type(exc) is ValueError else "missing or malformed plan"
            raise SystemExit(f"{c.name}: {message}") from None
    result = dict(schema=1, units="bytes", simulated=True, baseline_compared=bool(args.baseline_cli),
                  audit_matches=True, layers=40, cases=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
