"""Compare the first and last source tiles of a real pack with an independent reader.

Run with Python 3.12. Inputs are local paths. No network, model output or engine code.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import struct
import subprocess


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_at(file, offset, size):
    file.seek(offset)
    data = file.read(size)
    check(len(data) == size, "short read")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--shard", type=Path, action="append", default=[], help="Additional shards in split index order")
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    for flag in ["ple", "mtp", "mmproj"]:
        parser.add_argument("--" + flag, type=Path)
    args = parser.parse_args()
    files = {"model-0": args.model}
    command = [args.cli.resolve(), "inspect", "--json", "--model", args.model]
    for index, path in enumerate(args.shard, 1):
        command.extend(["--shard", path])
        files[f"model-{index}"] = path
    for flag in ["ple", "mtp", "mmproj"]:
        if path := getattr(args, flag):
            command.extend(["--" + flag, path])
            files[flag] = path
    inspected = json.loads(subprocess.check_output(command))
    compatibility = inspected["compatibility"]
    check(compatibility["convertible"] and not compatibility["payloads_verified"]
          and compatibility["execution"] == "unchecked", "inspection boundaries")
    native = compatibility["native_hip"]
    check(native["version"] == 1, "unknown runtime capabilities")
    for key in ("rdna4", "rdna4_device_routing", "mtp", "vision"):
        status = native[key]
        if key in ("mtp", "vision") and not inspected["features"][key]:
            check(status is None, f"spurious support for absent {key}")
        else:
            check(type(status["supported"]) is bool and
                  (status["supported"] or status.get("reason")), f"invalid {key} status")
    entries = {t["name"]: t for t in inspected["tensors"]}
    counts = Counter()
    with ExitStack() as stack:
        def opened(path):
            return stack.enter_context(path.open("rb"))

        pack = opened(args.pack)
        side = opened(args.pack.with_suffix(".spudple"))
        inputs = {key: opened(path) for key, path in files.items()}
        magic, major, _, flags, start, length, digest = struct.unpack(
            "<8sHHIQQ32s", read_at(pack, 0, 64)
        )
        check((magic, major, flags) == (b"SPUDPACK", 2, 0), "header")
        check(length <= 64 << 20, "manifest too large")
        directory = read_at(pack, start, length)
        check(hashlib.sha256(directory).digest() == digest, "manifest digest")
        manifest = json.loads(directory)
        for t in manifest["tensors"]:
            name = t["name"]
            source = entries.pop(name)
            label = manifest["sources"][t["source"]]["label"]
            check(label == source["source"] and label in inputs, f"{name} source")
            check(all(t[k] == source[k] for k in ["role", "encoding", "dims"]), name)
            offset = t["offset"]
            size = source["bytes"]
            layout = t["layout"]
            counts[t["encoding"]] += 1
            if layout == "ple4096":
                rows = t["dims"][1]
                row = size // rows
                per_page = 4096 // row
                for i in [0, per_page - 1, per_page, rows - 1]:
                    position = (i // per_page) * 4096 + (i % per_page) * row
                    raw = read_at(inputs[label], source["offset"] + i * row, row)
                    check(read_at(side, position, row) == raw, f"{name} row {i}")
                continue
            check(size == t["stored_bytes"], name)
            scalar = t["encoding"] in {"F32", "F16", "BF16"}
            check(layout == ("dense_le" if scalar else "block_le"), name)
            tile = 4096
            for pos in {0, ((size - 1) // tile) * tile}:
                n = min(tile, size - pos)
                raw = read_at(inputs[label], source["offset"] + pos, n)
                stored = read_at(pack, offset + pos, n)
                check(raw == stored, f"{name} byte {pos}")
        check(not entries, "incomplete tensor inventory")
    print("Sampled", counts.total(), "tensors across", len(counts), "encodings")


if __name__ == "__main__":
    main()
