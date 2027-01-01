"""Additional Rust perplexity comparison with stock llama.cpp and a Q8/Q8 control."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

from quality import ROOT, check_sources

SOURCES = ("crates/spud-format/src/graph.rs", "crates/spud-format/src/stream.rs",
           "tools/spud-pack/src/inputs.rs", "tools/spud-pack/src/gguf.rs")
NAMES = tuple(Path(src).stem for src in SOURCES)
MODES = ("stock", "q8", "q4", "nvfp4", "q8-serial")
GROUP_MODES = ("q8-groups", "q8-groups-serial", "q8-softmax", "q8-softmax-serial")
DIGEST = "f92117090abc8726b9e586bdf03593970c9b26bd07ab849d15b42f8d566bf165"


def corpus(cli, pack):
    lines = []
    for file, name in zip(SOURCES, NAMES, strict=True):
        text = (ROOT / file).read_text(encoding="utf-8-sig")
        tokens = json.loads(subprocess.check_output(
            [cli, "tokenize", "--model", pack, "--prompt", text[:7000]]))["tokens"][512:769]
        if len(tokens) != 257:
            raise ValueError(file)
        lines.append(f"{name} 0 257 " + " ".join(map(str, tokens)) + "\n")
    return "".join(lines).encode("ascii")


def checked(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Rust quality panel changed")


def score(mode, rows):
    if [r["name"] for r in rows] != list(NAMES):
        raise ValueError("incomplete or reordered Rust quality panel")
    for r in rows:
        if r["tokens"] != 257 or r["generated"] or r["ttft"] != 0 or not 0 < r["seconds"] < math.inf:
            raise ValueError("invalid teacher forcing")
        if mode != "stock":
            k = r["kernels"]
            if (r["ctx"] != 262144 or r["gpu_experts"] != 3270 or r["prefill_tile"] != 4096
                    or r["cpu_activations"] != "q8-k" or not r["mapped_decode"] or not r["promoted"]
                    or not 0 < r["gpu_bytes"] <= 12 << 30 or k["kv_v"] != mode.split("-")[0]
                    or k["fp32_scan"] != mode.endswith("-serial")
                    or k.get("gpu_prompt_groups", False) != (mode in GROUP_MODES)
                    or k.get("gpu_prompt_softmax", False) != mode.startswith("q8-softmax")
                    # The FP16 kernels have one schedule. Older records name no kernels.
                    or k.get("q8_prompt", True) is not True
                    or not all(k[flag] for flag in ("rdna4", "packed_kv", "stream_experts"))
                    or any(k.get(flag) for flag in ("early_stage", "compact_routing", "wide_experts", "device_routing"))):
                raise ValueError("unexpected runtime or cache")
    out = {}
    for name in ("nll", "prefill_nll"):
        if any(type(row.get(name)) not in (float, int) for row in rows):
            raise ValueError(f"{mode} missing {name}, rebuild the evaluator with both scoring passes")
        losses = [row[name] / 256 for row in rows]
        if not all(0 <= loss < 100 for loss in losses):
            raise ValueError("invalid next-token loss")
        out[name] = {key: math.exp(loss) for key, loss in zip(NAMES, losses, strict=True)}
        out[name]["aggregate"] = math.exp(statistics.mean(losses))
    return out


def report(folder, modes=MODES):
    results = {}
    for mode in modes:
        checked((folder / mode / "cases.txt").read_bytes())
        path = folder / mode / ("stock.jsonl" if mode == "stock" else "q8-k.jsonl")
        results[mode] = score(mode, [json.loads(line) for line in path.read_text().splitlines()])
    for mode in ("q8-serial", *GROUP_MODES):
        if mode in results and results["q8"]["nll"] != results[mode]["nll"]:
            raise ValueError(f"{mode} changed single-token losses")
    for mode in ("q8-groups", "q8-groups-serial"):
        if mode in results and results[mode]["prefill_nll"] != results[mode.replace("-groups", "")]["prefill_nll"]:
            raise ValueError(f"{mode} changed batched losses with identical host normalization")
    return dict(input_sha256=DIGEST, targets=len(NAMES)*256, perplexity=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path("target/release/spud.exe"))
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--decoder", type=Path)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--prompt-groups", action="store_true", help="compare both normalization and scan modes")
    args = parser.parse_args()
    modes = MODES + (GROUP_MODES if args.prompt_groups else ())
    if args.report:
        print(json.dumps(report(args.out, modes), indent=2, allow_nan=False))
    else:
        if not all((args.pack, args.decoder, args.table)):
            parser.error("provide --pack, --decoder and --table for preparation")
        check_sources(args.pack, args.decoder, args.table)
        data = corpus(args.cli, args.pack)
        checked(data)
        args.out.mkdir(parents=True, exist_ok=False)
        for mode in modes:
            (args.out / mode).mkdir()
            (args.out / mode / "cases.txt").write_bytes(data)
