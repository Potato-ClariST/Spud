"""Check the local GGUF tables and the linked P3 ABI without opening a GPU."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
MODELS = ("v35-iq3s", "v35-q4", "muse", "nano", "gs", "iq4", "q4")
# (GGUF type number, elements per block, bytes per block). These numbers
# are not the Spud dense_type identifiers in p16_any_<id>.
FORMATS = {
    "F32": (0, 1, 4), "F16": (1, 1, 2), "BF16": (30, 1, 2),
    "Q4_0": (2, 32, 18), "Q4_1": (3, 32, 20), "Q5_0": (6, 32, 22), "Q5_1": (7, 32, 24),
    "Q2_K": (10, 256, 84), "Q3_K": (11, 256, 110), "Q8_K": (15, 256, 292),
    "Q8_0": (8, 32, 34), "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176),
    "Q6_K": (14, 256, 210), "IQ2_XXS": (16, 256, 66), "IQ2_XS": (17, 256, 74),
    "IQ3_XXS": (18, 256, 98), "IQ4_NL": (20, 32, 18), "IQ3_S": (21, 256, 110),
    "IQ2_S": (22, 256, 82), "IQ4_XS": (23, 256, 136), "IQ1_M": (29, 256, 56),
    "IQ1_S": (19, 256, 50), "TQ1_0": (34, 256, 54), "TQ2_0": (35, 256, 66),
    "MXFP4": (39, 32, 17), "NVFP4": (40, 64, 36),
    "Q1_0": (41, 128, 18), "Q2_0": (42, 64, 18),
}
SLOTS = {
    "q5_in": ("p16_q5", 1), "q5_in_full": ("p16_q5_full", 2),
    "q5_out": ("p16_q5", 4), "q5_out_full": ("p16_q5_full", 8),
    "sparse": ("gqa8_tile_fast", 16), "mixed": ("gqa8_tile_fast", 32),
    "scan": ("gdn_w12_scan_packed", 64), "conv": ("conv_tile_unit", 128),
    "hc": ("prompt_hc_q8", 512), "xxs": ("input_fast_10", 1024),
    "iq3s": ("input_fast_12", 2048), "hcdown": ("mmq_q8", 4096),
}
OTHER = """
norm_pack_prompt p16_norm_pack norm_rows p16_pack p16_pack_pairs p16_glu_pack
pack_rows pack_reference iq3_pack_rows store_kv gqa8_merge_pack op_attn_128
op_attn_256 op_sparse_wave_256 merge_splits op_gdp_scan op_gdp_conv
p16_q8 p16_q8_full p16_q8_4 p16_q8_tail p16_any_10 p16_any_10_short
p16_any_11 p16_any_12 p16_run_up_iq3xxs p16_run_down_iq3xxs
fp_fast_10 fp_fast_12
""".split()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def field(key, value):
    """Serialized metadata types used for geometry by the seven GGUF headers."""
    def string(s):
        data = s.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    if isinstance(value, str):
        return string(key) + struct.pack("<I", 8) + string(value)
    if isinstance(value, list):
        return string(key) + struct.pack("<IIQ" + "i" * len(value), 9, 5, len(value), *value)
    return string(key) + struct.pack("<II", 4, value)


def check_header(model):
    """Verify the whole header hash and every serialized descriptor, not weight bytes."""
    path = Path(model["path"])
    size = path.stat().st_size
    start = model["data_start"]
    if size != model["size"] or not 24 <= start <= min(size, 64 << 20):
        raise ValueError(f"invalid file size or header size: {path}")
    with path.open("rb") as f:
        raw = f.read(start)
    tensors = model["tensors"]
    if (struct.unpack_from("<4sIQ", raw) != (b"GGUF", 3, len(tensors))
            or hashlib.sha256(raw).hexdigest() != model["header_sha256"]):
        raise ValueError(f"GGUF header mismatch: {path}")
    table = bytearray()
    for name, (enc, dims, offset) in tensors.items():
        kind, group, block = FORMATS[enc]
        if (not 1 <= len(dims) <= 4 or min(dims) < 1 or dims[0] % group
                or offset < 0 or start + offset + math.prod(dims) // group * block > size):
            raise ValueError(f"invalid tensor range or alignment: {path} {name}")
        b = name.encode("utf-8")
        table += struct.pack("<Q", len(b)) + b
        table += struct.pack("<I" + "Q" * len(dims) + "IQ", len(dims), *dims, kind, offset)
    alignment = model["meta"].get("general.alignment", 32)
    end = raw.find(table, max(24, start - len(table) - alignment + 1))
    if start % alignment or end < 0:
        raise ValueError(f"serialized GGUF tensor table mismatch: {path}")
    meta = model["meta"]
    fields = ("block_count", "nextn_predict_layers", "embedding_length", "attention.head_count",
              "attention.key_length", "attention.head_count_kv", "expert_used_count")
    for key in ["general.architecture", *(meta["general.architecture"] + "." + k for k in fields)]:
        if key in meta and raw.find(field(key, meta[key]), 24, end) < 0:
            raise ValueError(f"serialized geometry mismatch: {path} {key}")


def inventory(root):
    assets = read_json(root / "assets.json")
    assets.update(read_json(root / "unsloth/assets.json"))
    models, matrices = [], []
    for alias in MODELS:
        m = assets[alias]
        check_header(m)
        meta = m["meta"]
        arch = meta["general.architecture"]
        a = {k[len(arch) + 1:]: v for k, v in meta.items() if k.startswith(arch + ".")}
        mtp = a.get("nextn_predict_layers", 0)
        layers = a["block_count"] - mtp
        kv, d = a["attention.head_count_kv"], a["attention.key_length"]
        if isinstance(kv, list):
            if len(kv) != layers or len(set(kv) - {0}) != 1:
                raise ValueError(f"review per-layer KV geometry: {alias}")
            kv = max(kv)
        models.append(dict(model=alias, file=Path(m["path"]).name, arch=arch,
                           bytes=m["size"], header_bytes=m["data_start"],
                           header_sha256=m["header_sha256"], tensor_count=len(m["tensors"]),
                           trunk=layers, nextn=mtp, hidden=a["embedding_length"],
                           q_heads=a["attention.head_count"], kv_heads=kv, head_dim=d,
                           q8_kv_row_bytes=kv * d // 32 * 68, top_k=a.get("expert_used_count", "N/A")))
        groups = defaultdict(list)
        for name, (enc, dims, _) in m["tensors"].items():
            if name == "output.weight":
                role, op, index = "global", "output", -1
            elif hit := re.fullmatch(r"blk\.(\d+)\.(.+)\.weight", name):
                index, op = int(hit[1]), hit[2]
                role = "nextn" if index >= layers else "trunk"
            else:
                continue
            # Omit embeddings, vectors, small mixing matrices and 1D convolution.
            if len(dims) < 2 or dims[0] < 128 or dims[1] < 2 or "conv1d" in op:
                continue
            k, r = dims[:2]
            groups[role, op, enc, k, r, math.prod(dims[2:])].append(index)
        for (role, op, enc, k, r, count), indices in sorted(groups.items()):
            _, span, stride = FORMATS[enc]
            if (count > 1) != op.endswith("_exps"):
                raise ValueError(f"review planar tensor {alias} {op}")
            # Count one pass through each listed projection per token, including
            # conditionally active indexers. This is neither timing nor traffic.
            mac = k * r * len(indices) * (a["expert_used_count"] if count > 1 else 1)
            matrices.append(dict(model=alias, section=role, operation=op, encoding=enc,
                                 K=k, R=r, planes=count, row_bytes=k // span * stride,
                                 tensors=len(indices), estimated_trunk_mac=mac if role == "trunk" else "N/A",
                                 layers=" ".join(map(str, sorted(indices)))
                                 if role != "global" else "N/A"))
    return {"models.csv": models, "matrices.csv": matrices}


def abi(p, build):
    modules = {Path(row["Path"]).name: row["Hash"].lower() for row in records(p / "modules.csv")}
    if len(modules) != 8 or any(digest(p / "linked" / n) != h for n, h in modules.items()):
        raise ValueError("P3 linked module inventory mismatch")
    candidates = [f for f in build.glob("*/out/kernels.rs")
                  if all(f.with_name(n).is_file() and digest(f.with_name(n)) == h
                         for n, h in modules.items())]
    if len(candidates) != 1:
        raise ValueError(f"expected one P3 build with identical modules, got {candidates}")
    pattern = (r'KernelSpec\{name:c"(\w+)",signature:b"(\w+)",max:(\d+),'
               r'waves:(\d+),lds:(\d+),unit:Unit::(\w+)\}')
    specs = {n: rest for n, *rest in re.findall(pattern, candidates[0].read_text(encoding="utf-8"))}
    selected = read_json(p / "selection.json")
    if selected.keys() != SLOTS.keys():
        raise ValueError("review changed P3 slots")
    slots = defaultdict(list)
    markers = set()
    for name, (before, marker) in SLOTS.items():
        after = selected[name]
        if specs[before][0] != specs[after][0]:
            raise ValueError(f"incompatible signature: {before} / {after}")
        slots[after].append(name)
        markers.add((after, marker))

    check = p / "recheck/speed-1-F"
    run = read_json(check / "run.json")
    exe = digest(p / "spud-pipeline.exe")
    if run["exe_sha256"] != exe or run["env"]["SPUD_I8_PREFILL"] != "off":
        raise ValueError("unexpected F recheck executable or INT8 setting")
    log = (check / "live/worker.log").read_text(encoding="utf-8")
    seen = {(n, int(i)) for n, i in re.findall(r'pipeline launched "(\w+)" slot=(\d+)', log)}
    if seen != {m for m in markers if m[0] in run["require"]}:
        raise ValueError("unexpected F recheck launch markers")
    costs, inputs = {}, set()
    for r in records(p / "costs/kernels.csv"):
        if r["arm"] in ("F", "I") and r["task"] == "8k":
            key = r["arm"], r["kernel"]
            if key in costs or r["exe_sha256"] != exe:
                raise ValueError(f"invalid cost sample: {key}")
            inputs.add((r["input_sha256"], r["prompt"]))
            costs[key] = r["calls"]
    if len(inputs) != 1 or {k[0] for k in costs} != {"F", "I"}:
        raise ValueError("missing or incompatible F/I inputs")
    names = set(OTHER) | set(selected.values()) | {before for before, _ in SLOTS.values()}
    table = []
    for name in sorted(names):
        sig, limit, waves, lds, unit = specs[name]
        table.append(dict(kernel=name, signature=sig, unit=unit, max_threads=limit, waves=waves,
                          dynamic_lds=lds, selected_slots=" ".join(slots[name]) or "N/A",
                          F_recheck_markers=" ".join(str(i) for n, i in sorted(seen)
                                                      if n == name) or "N/A",
                          F_8k_calls=costs.get(("F", name), "N/A"),
                          I_8k_calls=costs.get(("I", name), "N/A")))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--build", type=Path, default=Path("target/wmma-pipeline/release/build/spud"))
    parser.add_argument("--write", action="store_true", help="write the three local CSV snapshots")
    args = parser.parse_args()
    tables = inventory(args.root)
    tables["abi.csv"] = abi(args.root / "pipeline/p3", args.build)
    for name, rows in tables.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        path = HERE / name
        if args.write:
            path.write_text(buf.getvalue(), encoding="utf-8", newline="\n")
        elif path.read_text(encoding="utf-8") != buf.getvalue():
            raise ValueError(f"snapshot changed: {name}")
        print(f"{name} {len(rows)}")


if __name__ == "__main__":
    main()
