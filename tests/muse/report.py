"""Generate the sanitized per-run records and the tables for the Muse report."""
import argparse
import json
from pathlib import Path
from bench import require, summary

CONTEXTS = (2048, 8192, 32768)
MARKER = "## Context measurements"


def read_runs(folder):
    rows = []
    for ctx in CONTEXTS:
        for i in (1, 2, 3):
            row = json.loads((folder / f"{ctx}-{i}/result.json").read_bytes())
            require((row["context"], row["trial"]) == (ctx, i), "wrong trial")
            rows.append(row)
    require(len({r["binary"] for r in rows}) == 1, "binary changed")
    return rows


def report(root, candidate):
    spud = read_runs(root / candidate)
    stock = read_runs(root / "stock-bench")
    for a, b in zip(spud, stock, strict=True):
        ctx = a["context"]
        require(a["prompt_hash"] == b["prompt_hash"], "different prompt")
        require(a["measurements"]["tile"] == 512, "different tile")
        r = a["measurements"]
        require(r["cold"]["sha256"] == r["retry"]["sha256"], "different retry")
        for phase, cached in (("cold", 0), ("retry", ctx - 65)):
            m = r[phase]
            require(m["prompt"] == ctx - 64 and m["cached"] == cached, "unexpected prefix")
            require(m["decode_tps"] > 0 and m["prefill_tps"] > 0, "missing timing")
        r["peak"] = {k: max(v, r["cold"]["peaks"][k], r["retry"]["peaks"][k])
                     for k, v in r["startup"].items()}
    for ctx in CONTEXTS:
        subset = [r["measurements"]["cold"] for r in spud if r["context"] == ctx]
        require(len({r["sha256"] for r in subset}) == 1, f"answer changed across {ctx} trials")
    return {name: dict(runs=rows, summary=summary(rows))
            for name, rows in (("spud", spud), ("stock", stock))}


def render(results):
    lines = [MARKER, "",
        "The [per-run results and summaries](results/round4e-muse.json) cover three fresh processes per context and engine. "
        "The [driver](../tests/muse/bench.py) used the same Rust archive text and the same IQ3_XXS GGUF. "
        "Each Spud process served one uncached prompt followed by an identical retry. "
        "The host was a Ryzen 7 5700X3D with 64 GiB RAM and a Radeon RX 9070 XT, display driver 32.0.32029.2010, "
        "Windows HIP runtime 71726434, gfx1201 wave32. Spud was built in release mode with ROCm SDK 10.2.0. "
        "Spud used the quantized path and a 512-row tile. Both sides used Q8_0 keys and values, greedy decoding, seed 42 and a 32-token output limit. "
        "Each context retained 64 positions beyond the measured input length. The OS file cache was left in place.",
        "", "Each cell reports the median (minimum–maximum). Process-to-ready includes source verification, "
        "tokenizer setup and GPU loading. Load covers allocation and staging. TTFT ends at the first sampled token. "
        "The retry prefills one token. Decode rates count intervals after the first token.", ""]

    def table(backend, columns):
        lines.append("| Context | " + " | ".join(title for title, *_ in columns) + " |")
        lines.append("| ---: |" + " ---: |" * len(columns))
        for ctx in CONTEXTS:
            row = [f"{ctx//1024}K"]
            for title, field, *unit in columns:
                stats = results[backend]["summary"][f"{ctx}/{field}"]
                require(stats["n"] == 3, field)
                factor = unit[0] if unit else 1
                mid, low, high = [stats[k]/factor for k in ("median", "low", "high")]
                if field == "cold/prompt":
                    row.append(f"{int(mid):,}")
                else:
                    row.append(f"{mid:,.3f} ({low:,.3f}–{high:,.3f})")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    table("spud", [("Input tokens", "cold/prompt"), ("Verify, s", "verify_s"),
                   ("Load, s", "load_s"), ("Process to ready, s", "ready_s")])
    for phase, name in (("cold", "Uncached"), ("retry", "Cached retry")):
        lines.extend(["### " + name, ""])
        table("spud", [("TTFT, s", f"{phase}/ttft_s"), ("Prefill tok/s", f"{phase}/prefill_tps"),
                       ("Decode tok/s", f"{phase}/decode_tps"), ("Total, s", f"{phase}/total_s")])
    lines.extend(["### Memory", "",
        "HIP used VRAM and DXGI usage are sampled through load and inference. They may miss shorter transients. "
        "Host RAM is the process peak working set reported by Windows. The raw report also includes private bytes "
        "and peak commit. Mapped RAM is part of host memory.", ""])
    table("spud", [("HIP used GiB", "peak/vram", 2**30), ("DXGI local GiB", "peak/dxgi_local", 2**30),
                   ("DXGI non-local MiB", "peak/dxgi_non_local", 2**20),
                   ("Host peak MiB", "peak/process_peak_working_set", 2**20)])
    lines.extend(["### Stock CLI", "",
        "The comparison used the ROCm build of llama-cli 13550, commit 60623daf3, with automatic projector loading "
        "disabled, Flash Attention enabled and no warmup. Rates are the CLI's own displayed numbers. "
        "Wall time includes process startup and exit. Prompt hashes in the records were computed by Spud for the "
        "shared input text. The CLI did not expose separate allocation or cached retry figures.", ""])
    table("stock", [("Prompt tok/s", "prefill_tps"), ("Generation tok/s", "decode_tps"),
                    ("Process total, s", "process_s")])
    lines.extend(["### Relative throughput", "",
        "These ratios divide Spud cold medians by the stock CLI medians. The two programs have different "
        "time boundaries, so treat them as throughput comparisons only. The stock comparison does not use "
        "the Spud retry cache.", "",
        "| Context | Prefill vs stock | Decode vs stock |", "| ---: | ---: | ---: |"])
    for ctx in CONTEXTS:
        values = []
        for field in ("prefill_tps", "decode_tps"):
            spud = results["spud"]["summary"][f"{ctx}/cold/{field}"]["median"]
            stock = results["stock"]["summary"][f"{ctx}/{field}"]["median"]
            values.append(f"{100*spud/stock:.1f}%")
        lines.append(f"| {ctx//1024}K | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--candidate", default="spud-bench")
    args = parser.parse_args()
    data = report(args.root, args.candidate)
    docs = Path(__file__).resolve().parents[2] / "docs"
    page = docs / "muse-30b.md"
    original = page.read_text(encoding="utf8").split(MARKER)[0].rstrip()
    page.write_text(original + "\n\n" + render(data), encoding="utf8", newline="\n")
    (docs / "results/round4e-muse.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
