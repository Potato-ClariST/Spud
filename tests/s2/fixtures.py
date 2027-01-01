"""Generate identical explicit input IDs and verify pinned S2 sources."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

DECODER = "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"
TABLE = "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec"
GRAPH = "4ae6efe2f89e3b5d3ce2fd7d9525cbafbf112c2435bd183760d1c8b6242f2338"
SCRIPT = "137166c1c2696ede979f757b4c6a718101cad9c1c80a69e07d3c55629f5a3c9c"
SHORT = [760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369,
         19241, 13, 248044, 248044, 760, 248046, 314, 16, 10, 16, 28, 17]


def check_sources(pack, decoder, table):
    with pack.open("rb") as f:
        magic, major, _, _, offset, size, digest = struct.unpack("<8sHHIQQ32s", f.read(64))
        if magic != b"SPUDPACK" or major != 2 or size > 64 << 20:
            raise ValueError("expected pack v2")
        f.seek(offset)
        raw = f.read(size)
    manifest = json.loads(raw)
    if hashlib.sha256(raw).digest() != digest or manifest["graph_sha256"] != GRAPH:
        raise ValueError("wrong manifest or graph")
    if [s["sha256"] for s in manifest["sources"]] != [DECODER, TABLE]:
        raise ValueError("wrong source pair")
    ple, = [t for t in manifest["tensors"] if t["role"] == "ple"]
    if (ple["source"], ple["encoding"], ple["dims"]) != (1, "Q8_0", [128, 160003584]):
        raise ValueError("wrong table")
    for path, expected in [(decoder, DECODER), (table, TABLE)]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"wrong source {path.name}")


def write_cases(cli, pack, out):
    def encode(text):
        return json.loads(subprocess.check_output(
            [cli, "tokenize", "--model", pack, "--prompt", text]))["tokens"]

    out.mkdir(parents=True, exist_ok=True)
    script = (Path(__file__).resolve().parents[1] / "fixtures/optimizer-5ada87c.txt").read_text(
        encoding="utf-8-sig")
    if hashlib.sha256(script.encode("utf-8")).hexdigest() != SCRIPT:
        raise ValueError("S2 frozen optimizer fixture changed")
    prompt = encode("# The project codename is Marigold.\n" + script + "\n# The project codename is")
    answer = encode(" Marigold")
    code = encode(script)[512:769]
    if len(prompt) != 2287 or answer != [2783, 339, 787]:
        raise ValueError("retrieval fixture changed")
    for name, ids, take in [
        ("short", SHORT, set(range(len(SHORT)))),
        ("code", code, set(range(len(code)))),
        ("long", prompt + answer[:-1], {2050, 2051, 2054} |
         set(range(len(prompt)-1, len(prompt)+len(answer)-1))),
    ]:
        recipe = "".join(f"{i} {int(p in take)}\n" for p, i in enumerate(ids))
        (out / f"{name}.txt").write_bytes(recipe.encode("ascii"))
        print(name, len(ids), hashlib.sha256(recipe.encode("ascii")).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["cli", "pack", "decoder", "table", "out"]:
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    check_sources(args.pack, args.decoder, args.table)
    write_cases(args.cli.resolve(), args.pack, args.out)
