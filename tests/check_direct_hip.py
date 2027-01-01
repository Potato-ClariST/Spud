"""RX 9070 XT integration checks for GGUF text, draft verification and vision.

Each worker is isolated. Compare identical input, prompt tile and sampling.
Use --cases to select a subset. Results contain hashes and resource counters.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import struct
import subprocess
import zlib

from muse.serve import command, open_worker, request, require
from nemochonk.inventory import IQ2, MUSE, NANO, WARM, inventory, turn


def square(rgb, side=112):
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))
    data = (b"\0" + bytes(rgb) * side) * side
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def vision(worker):
    for color, value in [("red", (255, 0, 0)), ("blue", (0, 0, 255))]:
        parts = [dict(type="image_url", image_url=dict(url=square(value))),
                 dict(type="text", text="What color is this image? Answer with one word.")]
        body = request(parts, limit=128)
        body["reasoning_effort"] = "low"
        reply = worker.http("/v1/chat/completions", body)
        answer = reply["choices"][0]["message"]["content"].strip().lower().rstrip(".")
        require(answer == color, f"expected {color}, got {answer}")
        require(reply["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
                "reused an image prefix")
    parts[0]["image_url"]["url"] = "data:image/png;base64,AAAA"
    worker.http("/v1/chat/completions", body, code=400)


def retry(worker, family):
    """Reclaim all loans for the next prompt, then sample from a restored prefix."""
    body = request(WARM, limit=32)
    body.update(temperature=0.6, top_k=20, seed=42, reasoning_effort="low")
    original = worker.ask(body)
    cached = worker.ask(body)
    require(original["sha256"] == cached["sha256"], "seeded retry changed")
    require(cached["cached"] == original["prompt"] - 1, "prefix restore")
    metrics = worker.event(f"{family} metrics")
    require(metrics["speculation"] == "ngram" and metrics["gpu_sampling"], "sampled lookup")
    # Penalties require the entire prefix. Keep those on the single-row path.
    worker.ask(dict(body, presence_penalty=0.2))
    metrics = worker.event(f"{family} metrics")
    require(metrics["speculation"] == "off" and metrics["gpu_sampling"], "penalty fallback")


CASES = ["muse", "muse-graph", "muse-ngram", "muse-128", "muse-draft",
         "nano", "nano-ngram", "nano-mtp", "nano-cache50", "muse-f16", "muse-q8", "nano-q8",
         "muse-cli", "nano-cli"]


def image_cli(cli, model, folder, flags):
    folder.mkdir()
    image = folder / "red.png"
    image.write_bytes(base64.b64decode(square((255, 0, 0), 448).split(",")[1]))
    cmd = [str(cli), "resident", "--model", str(model), *flags, "--image", str(image),
           "--prompt", "What color is the image? Answer with one word.", "--generate", "128"]
    result = subprocess.run(cmd, capture_output=True, timeout=300)
    (folder / "worker.log").write_bytes(result.stderr)
    require(result.returncode == 0, result.stderr.decode(errors="replace")[-400:])
    reply = json.loads(result.stdout)
    require(reply["prompt_tokens"] >= 256 and "red" in reply["text"].lower(), "image CLI")
    print("448px image passed", flush=True)


def run(args, case):
    nano = case.startswith("nano")
    model = args.models / NANO / IQ2 if nano else args.models / MUSE
    tile = 4096 if nano else 128 if case in ("muse-draft", "muse-128") else 2048
    flags = ["--ctx", "16384", "--prefill-chunk", str(tile),
             "--host-headroom-mib", "2048"]
    if nano:
        flags += ["--gpu-mib", str(args.gpu_mib)]
    mode = "off"
    if case.endswith("-ngram"):
        mode = "ngram"
        flags += ["--ngram"]
    elif case.endswith("-draft"):
        mode = "dflash2"
        draft = args.nano_draft if nano else model.parent / "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        require(draft, "supply --nano-draft with a tlwu safetensors directory or SWIM GGUF")
        flags += ["--dflash2", str(draft)]
    elif case.endswith("-mtp"):
        mode = "companion"
        flags += ["--mtp", str(args.models / NANO / f"mtp-{NANO}-Q8_0.gguf")]
    visual = case.endswith(("-f16", "-q8", "-cli"))
    if visual:
        suffix = "F16" if case.endswith("-f16") else "Q8_0"
        name = NANO if nano else "Muse-Glimmer-1.5-30B"
        flags += ["--mmproj", str(model.parent / f"mmproj-{name}-{suffix}.gguf")]
    for key in ["SPUD_MUSE_IQ_REPACK", "SPUD_MUSE_GRAPH"]:
        os.environ[key] = "1" if case.endswith("-graph") else "0"
    os.environ.pop("SPUD_PROFILE_NEMOCHONK", None)
    os.environ.pop("SPUD_NC_CACHE_PERCENT", None)
    if case == "nano-cache50":
        os.environ["SPUD_NC_CACHE_PERCENT"] = "50"
    family = "NemoChonk" if nano else "Dense"
    folder = args.out / case
    print(case, flush=True)
    if case.endswith("-cli"):
        return image_cli(args.cli, model, folder, flags)
    flags += ["--no-profile"]
    with open_worker(command(str(args.cli), str(model), *flags), folder) as worker:
        if visual:
            vision(worker)
            print("red, blue, malformed URL passed", flush=True)
            return
        startup = worker.event(f"{family} startup")
        require(startup["audit"] and startup["overhead"]["tile"] == tile, "placement")
        if case == "nano-draft":
            require(0 < startup["draft_gpu"] < startup["gpu_allocated"] <= args.gpu_mib * 2**20,
                    "missing draft budget or oversubscribed GPU")
        if case == "nano-cache50":
            require(startup["mapped_shadows"] and 0 < startup["cache_slots"] <=
                    startup["vram_experts"] // 2, "expected pinned shadows")
        for key, prompt, limit in [("warm", WARM, 64), ("inventory", inventory(), 2048)]:
            row = turn(worker, family, prompt, limit)
            (folder / f"{key}.json").write_text(json.dumps(row, indent=2), encoding="utf8")
            m = row["worker"]
            require(row["finish"] == "stop" and row["has_answer"], "incomplete response")
            require(m["gpu_sampling"] and m["speculation"] == mode, "decode mode")
            if key == "inventory":
                if mode in ("ngram", "dflash2"):
                    require(0 < m["lookup"]["accepted"] <= m["lookup"]["proposed"], "empty draft")
                if mode == "dflash2":
                    timing = m["lookup"]["flash"]
                    require(0 < timing["rounds"] < m["generated"] and
                            timing["proposal_s"] > 0 and timing["verification_s"] > 0,
                            "draft never ran or was not verified")
                if mode == "companion":
                    require(sum(m["mtp"]["accepted"]) > 0, "no accepted MTP")
                if case.endswith("-graph"):
                    require(m["graph_steps"] > 0, "graph never ran")
                if nano and not startup["weights"]["pageable"] and startup["mapped_shadows"]:
                    require(m["decode_hits"]["pageable"] == 0 and m["borrowed_slots"] > 0,
                            "unexpected spill or missing scratch loan")
                print(m["generated"], round(m["decode_tps"], 2), row["channels_sha256"][:16],
                      m["lookup"], flush=True)
            reference = args.out / ("nano" if nano else "muse-128" if tile == 128 else "muse") / f"{key}.json"
            if reference.exists() and reference.parent != folder:
                control = json.loads(reference.read_text(encoding="utf8"))
                for field in ["request_sha256", "channels_sha256", "usage", "finish"]:
                    require(row[field] == control[field], f"{case} {key} {field} mismatch")
                if nano:
                    require(m["tokens_sha256"] == control["worker"]["tokens_sha256"], "token ID mismatch")
        if case.endswith("-ngram"):
            retry(worker, family)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gpu-mib", default=12800, type=int)
    parser.add_argument("--nano-draft", type=Path)
    parser.add_argument("--cases", choices=CASES + ["nano-draft"], nargs="+", default=CASES)
    opts = parser.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    failures = []
    for name in opts.cases:
        try:
            run(opts, name)
        except Exception as exc:
            failures.append(name)
            print(name, str(exc)[-500:], flush=True)
    require(not failures, f"failed cases {failures}")
