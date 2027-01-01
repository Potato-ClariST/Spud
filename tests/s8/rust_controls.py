"""Frozen Rust prompts, paired prefill checks and independent window scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

from quality import ROOT
from kv_rust import checked, NAMES


SOURCES = {
    "decoder": "crates/spud-reference/src/decoder.rs",
    "api": "crates/spud/src/resident/serve/api.rs",
    "sampling": "crates/spud/src/resident/serve/sample.rs",
    "capacity": "crates/spud/src/plan/capacity.rs",
    "chat": "crates/spud-chat/src/chat.rs",
    "tokenizer": "crates/spud-chat/src/tokenizer.rs",
}
OFFSETS = (192, 768)
NEW = tuple(f"{name}_{off}" for name in SOURCES for off in OFFSETS)
PANEL = (*NAMES, *NEW)
DIGEST = "385e4cd754795d2e1d6fa0145ba477608ae99a297422bccb18071f206d408c00"
MODES = ("wmma", "serial", "wmma_scalar", "serial_scalar")


def frozen():
    original = (ROOT / "tests/fixtures/phase-e-rust.txt").read_text(encoding="ascii")
    checked(original.encode("ascii"))
    extra = (ROOT / "tests/fixtures/phase-e-rust-extra.txt").read_text(encoding="ascii")
    data = (original + extra).encode("ascii")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Rust panel changed from 06e8b33")
    return data


def check_sources(cli, model):
    lines = []
    for name, path in SOURCES.items():
        source = (ROOT / path).read_text(encoding="utf-8-sig")[:7000]
        raw = subprocess.check_output([cli, "tokenize", "--model", model, "--prompt", source])
        tokens = json.loads(raw)["tokens"]
        for off in OFFSETS:
            ids = tokens[off:off + 257]
            if len(ids) != 257:
                raise ValueError(f"short source {name}")
            lines.append(f"{name}_{off} 0 257 " + " ".join(map(str, ids)) + "\n")
    if "".join(lines) != (ROOT / "tests/fixtures/phase-e-rust-extra.txt").read_text(encoding="ascii"):
        raise ValueError("source text or tokenizer changed from 06e8b33")


def load(folder):
    data = (folder / "rust.txt").read_text(encoding="ascii").encode("ascii")
    if data != frozen():
        raise ValueError("Rust controls changed")
    targets = {name: list(map(int, line.split()[4:]))
               for name, line in zip(PANEL, data.decode("ascii").splitlines(), strict=True)}
    scores = {mode: {} for mode in ("stock", *MODES)}
    for file, modes in [("stock-rust", ("stock",)), ("spud-rust", MODES)]:
        lines = (folder / (file + ".jsonl")).read_text().splitlines()
        order = [(case, mode) for case in PANEL for mode in modes]
        for (name, mode), line in zip(order, lines, strict=True):
            r = json.loads(line)
            if (r["name"] != name or r.get("mode", "stock") != mode or r["tokens"] != 257
                    or r["ctx"] != 262144 or r["kv_k"] != "q8" or r["kv_v"] != "q8"
                    or (mode != "stock" and (r["gpu_experts"] != 3270 or r["tile"] != 4096))):
                raise ValueError(f"wrong settings for {name} {mode}")
            rows = r["rows"]
            if (len(rows) != 256 or any(not 0 <= x < 2560 or type(y) is not int
                                        or not 0 <= y < 248320 for x, y in rows)
                    or not math.isclose(sum(x for x, _ in rows), r["prefill_nll"], rel_tol=1e-10)):
                raise ValueError("invalid loss or top ID")
            scores[mode][name] = rows
    return scores, targets


def layer_report(folder, scores):
    """Keep the instrumented reference separate and cross-check its predictions."""
    traced = (folder / "stock-layers.jsonl").read_text().splitlines()
    for name, line in zip(NAMES, traced, strict=True):
        row = json.loads(line)
        if (row["name"] != name or row["ctx"] != 262144 or row["kv_k"] != "q8"
                or row["kv_v"] != "q8" or row["rows"] != scores["stock"][name]):
            raise ValueError(f"trace changed stock predictions for {name}")
    lines = (folder / "spud-layers.jsonl").read_text().splitlines()
    modes = ("wmma", "serial")
    keys = [(n, m, r) for n in NAMES for m in modes for r in (False, True)]
    errors, heads, split = {}, {}, {}
    for (name, mode, reset), line in zip(keys, lines, strict=True):
        row = json.loads(line)
        values = row["rel_l2"]
        halves = row["layer_23"]
        if (len(halves) != 5 or any(not 0 <= v < math.inf for v in halves)
                or split.setdefault(name, halves) != halves):
            raise ValueError("invalid layer 23 split")
        if (row["name"] != name or row["mode"] != mode or row["reset"] is not reset
                or len(values) != 40 or any(not 0 <= v < math.inf for v in values)
                or not 0 <= row["nll"] < 25600):
            raise ValueError("bad residual trace")
        if reset:
            if heads.setdefault(name, row["nll"]) != row["nll"]:
                raise ValueError("head loss differs for identical residual")
        elif not math.isclose(row["nll"], sum(x for x, _ in scores[mode][name]), rel_tol=1e-10):
            raise ValueError(f"trace changed Spud predictions for {name}")
        errors.setdefault((mode, reset), []).append(values)
    return {
        "original_head_only_ppl": math.exp(math.fsum(heads.values()) / (256 * len(NAMES))),
        "layer_23_mean_relative_l2": dict(zip(
            ("attention", "scalar_attention", "ffn", "ffn_cpu_grouping", "ffn_host_overflow"),
            (statistics.mean(values) for values in zip(*split.values(), strict=True)), strict=True)),
        "original_mean_relative_l2": {
            mode + ("_same_input" if reset else "_cumulative"): [
                statistics.mean(layer) for layer in zip(*values, strict=True)]
            for (mode, reset), values in errors.items()
        },
    }


def report(folder, layers=False):
    scores, targets = load(folder)
    result = {"input_sha256": DIGEST, "windows": {}, "groups": {}}
    if layers:
        result["residuals"] = layer_report(folder, scores)
    for name in PANEL:
        result["windows"][name] = {
            mode: math.exp(statistics.mean(row[0] for row in by_case[name]))
            for mode, by_case in scores.items()}
    for label, panel in [("original", NAMES), ("additional", NEW), ("combined", PANEL)]:
        group = result["groups"][label] = {"targets": 256 * len(panel)}
        for mode, by_case in scores.items():
            pairs = [(row, stock, target) for name in panel
                     for row, stock, target in zip(by_case[name], scores["stock"][name],
                                                    targets[name], strict=True)]
            delta = [row[0] - stock[0] for row, stock, _ in pairs]
            gaps = [statistics.mean(delta[i:i+256]) for i in range(0, len(delta), 256)]
            group[mode] = {
                "ppl": math.exp(statistics.mean(row[0] for row, _, _ in pairs)),
                "relative_pct": 100 * math.expm1(statistics.mean(delta)),
                "windows_lower_loss": sum(x < 0 for x in gaps),
                "correct_top1": sum(row[1] == target for row, _, target in pairs),
                "changed_top1": sum(row[1] != stock[1] for row, stock, _ in pairs),
                "same_top1_delta_nll": math.fsum(row[0] - stock[0] for row, stock, _ in pairs
                                                  if row[1] == stock[1]),
                "changed_top1_delta_nll": math.fsum(row[0] - stock[0] for row, stock, _ in pairs
                                                     if row[1] != stock[1]),
                "largest_loss_increase": max(delta),
                "largest_loss_decrease": min(delta),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--check-sources", metavar="CLI", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--layers", action="store_true")
    args = parser.parse_args()
    if args.check_sources:
        if not args.model:
            parser.error("--check-sources needs --model")
        check_sources(args.check_sources, args.model)
    if args.prepare:
        args.folder.mkdir(exist_ok=True, parents=True)
        (args.folder / "rust.txt").write_bytes(frozen())
    else:
        print(json.dumps(report(args.folder, args.layers), indent=2, allow_nan=False))
