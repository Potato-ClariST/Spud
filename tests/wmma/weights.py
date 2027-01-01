"""Offline provenance check. Only hash model files from the local benchmark manifest."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from bench import reader
from report import write


def checked(path, size, modified):
    s = path.stat()
    if (s.st_size, s.st_mtime_ns) != (size, modified):
        raise ValueError(f"modified model: {path.name}")


def scan(path, asset, sizes):
    header = asset.get("data_start")
    whole = hashlib.sha256()
    records = {}
    with path.open("rb") as source:
        def feed(count, part=None):
            while count > 0:
                chunk = source.read(min(count, 8 << 20))
                if not chunk:
                    raise EOFError(path.name)
                count -= len(chunk)
                whole.update(chunk)
                if part is not None:
                    part.update(chunk)

        if header is not None:
            feed(header)
            if whole.hexdigest() != asset["header_sha256"]:
                raise ValueError("GGUF header changed")
            for name, (fmt, shape, offset) in sorted(asset["tensors"].items(), key=lambda x: x[1][2]):
                block, width = sizes[fmt]
                items = math.prod(shape)
                if items % block or header + offset < source.tell():
                    raise ValueError(f"invalid tensor block or offset: {name}")
                feed(header + offset - source.tell())
                digest = hashlib.sha256()
                feed(items // block * width, digest)
                records[name] = (fmt, tuple(shape), digest.hexdigest())
        feed(asset["size"] - source.tell())
    return whole.hexdigest(), records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("gguf_py", type=Path)
    args = ap.parse_args()
    sizes = {tag.name: config for tag, config in reader(args.gguf_py).GGML_QUANT_SIZES.items()}
    assets = json.loads((args.root/"assets.json").read_text(encoding="utf-8"))
    by_path = {Path(v["path"]).resolve() for v in assets.values()}
    # Include drafter packs and selectors that are passed to workers separately.
    for entry in sorted(args.root.glob("*/run.json")):
        cmd = json.loads(entry.read_text(encoding="utf-8"))["cmd"]
        for arg in ("--expert-profile", "--draft-model", "--mtp-draft-vocab", "--ple-gguf", "--draft"):
            if arg in cmd:
                path = Path(cmd[cmd.index(arg)+1]).resolve()
                if path.is_file() and path not in by_path:
                    by_path.add(path)
                    s = path.stat()
                    assets[f"aux-{len(assets)}"] = dict(path=str(path), size=s.st_size, modified_ns=s.st_mtime_ns)
    rows, tensors = [], {}

    @lru_cache(maxsize=None)
    def file_result(device, ino, size, modified_ns, header):
        return scan(path, asset, sizes)

    for key, asset in assets.items():
        path = Path(asset["path"])
        checked(path, asset["size"], asset["modified_ns"])
        st = path.stat()
        digest, records = file_result(st.st_dev, st.st_ino or str(path.resolve()), st.st_size,
                                      st.st_mtime_ns, asset.get("header_sha256"))
        checked(path, st.st_size, st.st_mtime_ns)
        tensors[key] = records
        tok = asset.get("tokenizer", {})
        row = dict(asset=key, name=path.name, size=st.st_size, sha256=digest,
                   header_sha256=asset.get("header_sha256"), tensors=len(records) or None,
                   tokenizer_sha256=asset.get("tok_sha"), pre=tok.get("tokenizer.ggml.pre"),
                   eos=tok.get("tokenizer.ggml.eos_token_id"))
        for field in ("ggml.tokens", "ggml.merges", "chat_template"):
            value = tok.get("tokenizer." + field)
            if isinstance(value, dict):
                row[field+"_sha256"] = value["sha256"]
                row[field+"_n"] = value["count"]
        rows.append(row)
        print(key, digest, len(records), flush=True)
    comparisons = []
    for tag in ("gs", "iq4", "q4"):
        left, right = tensors[tag], tensors[tag+"-trunk"]
        if not left or not right:
            raise ValueError(tag)
        shared = set(left) & set(right)
        equal = Counter(left.values()) & Counter(right.values())
        comparisons.append(dict(model=tag, source=len(left), trunk=len(right), same_name=len(shared),
                                same_name_bytes=sum(left[k] == right[k] for k in shared),
                                same_geometry_and_bytes=sum(equal.values())))
    write(args.root/"weights.csv", rows)
    write(args.root/"trunk.csv", comparisons)
    (args.root/"tensor-digests.json").write_text(json.dumps(tensors), encoding="utf8")
    print(comparisons)


if __name__ == "__main__":
    main()
