"""Prepare five frozen chats plus four Rust windows for one s8_quality run, or grade it offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "s8"))
import kv_rust
import phase_e
import phase_e_chat as chat

CHAT_SHA256 = "d10be5768bf5c707b609e7a9d724dbe24d23feeed8300c14896080849342da60"
RUST = kv_rust.ROOT / "tests/fixtures/phase-e-rust.txt"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def joined(chat_data):
    if sha(chat_data) != CHAT_SHA256:
        raise ValueError("chat input IDs changed")
    # The checked-in Rust fixture can have CRLF on Windows. Match phase_e.prepare.
    rust = RUST.read_text(encoding="ascii").encode("ascii")
    kv_rust.checked(rust)
    return chat_data + rust


def inputs(data):
    return dict(chat_sha256=CHAT_SHA256, rust_sha256=kv_rust.DIGEST, joined_sha256=sha(data))


def prepare(folder, model, cli):
    chat_dir, short_dir = folder / "chat", folder / "short"
    if any(path for d in (chat_dir, short_dir) for path in d.glob("*.jsonl")):
        raise ValueError("results already exist, use a fresh folder")
    with tempfile.TemporaryDirectory() as temp:
        chat.prepare(cli, model, Path(temp))
        data = (Path(temp) / "cases.txt").read_bytes()
    panel = joined(data)
    targets = {chat_dir / "cases.txt": data, short_dir / "cases.txt": panel}
    if any(p.exists() and p.read_bytes() != raw for p, raw in targets.items()):
        raise ValueError("refusing to replace different inputs")
    for path, raw in targets.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
    return inputs(panel)


def rows(raw):
    return [json.loads(line) for line in raw.splitlines()]


def grade_rust(stock, hip):
    if (len(stock) != 1 + len(kv_rust.NAMES)
            or any(r["ctx"] != 262144 or r["kv_k"] != "q8" or r["kv_v"] != "q8" for r in stock)):
        raise ValueError("unexpected Rust stock controls")
    phase_e.check_generation(stock[0], "middle", 32768)
    return dict(targets=256 * len(kv_rust.NAMES),
                stock=kv_rust.score("stock", stock[1:]), spud=kv_rust.score("q8-groups", hip))


def hip_settings(hip):
    if len(hip) != len(chat.LIMITS) + len(kv_rust.NAMES):
        raise ValueError("expected nine HIP results")
    keys = ("ctx", "kernels", "prefill_tile", "gpu_experts", "cpu_activations", "mapped_decode", "gpu_bytes")
    first = hip[0]
    for row in hip:
        if (any(row[key] != first[key] for key in keys) or row["mapped_decode"] is not True
                or type(row["promoted"]) is not int or row["promoted"] <= 0):
            raise ValueError("inconsistent HIP settings or no promotion")
    # kv_rust.score validates the placement and the wide-groups kernel combination.
    flags = ("rdna4", "packed_kv", "stream_experts", "gpu_prompt_groups", "fp32_scan", "wmma_scores",
             "gpu_prompt_softmax", "device_routing", "wide_experts", "stage_16", "fused_decode")
    selected = {key: first["kernels"].get(key) for key in flags}
    if any(v is not None and type(v) is not bool for v in selected.values()):
        raise ValueError("invalid kernel flags")
    return dict(ctx=first["ctx"], kv_v=first["kernels"]["kv_v"], gpu_experts=first["gpu_experts"],
                prefill_tile=first["prefill_tile"], cpu_activations=first["cpu_activations"],
                gpu_bytes=first["gpu_bytes"], mapped_decode=first["mapped_decode"], kernels=selected)


def grade_chat(data, stock, hip, model, basalt):
    # Keep the original chat grader, including independent Basalt IDs, EOS and placement checks.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "cases.txt").write_bytes(data)
        (root / "stock.jsonl").write_bytes(stock)
        (root / "q8-k.jsonl").write_bytes(hip)
        result = chat.report(root, model, basalt, compact=True)
    for mode, raw in (("stock", stock), ("q8-k", hip)):
        for row in rows(raw):
            ids = row["generated"]
            case = result["cases"][row["name"]]
            case["prompt_tokens"] = row["tokens"]
            case[mode].update(generated_tokens=len(ids),
                              ids_sha256=sha(b"".join(i.to_bytes(4, "little") for i in ids)))
    result["passed"] = {mode: sum(c[mode]["passed"] for c in result["cases"].values())
                        for mode in ("stock", "q8-k")}
    return result


def report(folder, model, stock_chat, stock_rust, basalt):
    data = (folder / "chat/cases.txt").read_bytes()
    panel = joined(data)
    if (folder / "short/cases.txt").read_bytes() != panel:
        raise ValueError("joined panel differs from frozen inputs")
    raw = (folder / "short/q8-k.jsonl").read_bytes()
    hip = rows(raw)
    settings = hip_settings(hip)
    count = len(chat.LIMITS)
    chat_ref, rust_ref = stock_chat.read_bytes(), stock_rust.read_bytes()
    rust = grade_rust(rows(rust_ref), hip[count:])
    chats = grade_chat(data, chat_ref, b"".join(raw.splitlines(keepends=True)[:count]), model, basalt)
    return dict(schema=1, inputs=inputs(panel), hip=settings, chat=chats, rust=rust,
                controls=dict(stock_chat_sha256=sha(chat_ref), stock_rust_sha256=sha(rust_ref),
                              hip_results_sha256=sha(raw), ids_encoding="u32le"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prepare", type=Path, metavar="CLI", help="prepare cases without running inference")
    parser.add_argument("--stock-chat", type=Path)
    parser.add_argument("--stock-rust", type=Path)
    parser.add_argument("--basalt", type=Path, help="pinned Basalt checkout for independent token checks")
    args = parser.parse_args()
    controls = (args.stock_chat, args.stock_rust, args.basalt)
    if args.prepare:
        if any(controls):
            parser.error("use --prepare separately from grading")
        result = prepare(args.folder, args.model, args.prepare)
    else:
        if not all(controls):
            parser.error("grading requires --stock-chat, --stock-rust and --basalt")
        if not __debug__:
            parser.error("grading needs Python assertions for the pinned Basalt check")
        result = report(args.folder, args.model, *controls)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
