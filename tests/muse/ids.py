"""Use llama-perplexity's own input IDs when comparing next-token losses."""
from pathlib import Path
import argparse
import json
import struct


def extract(source):
    with source.open("rb") as f:
        if f.read(8) != b"_logits_":
            raise ValueError("unexpected stock logit file")
        ctx, vocab, n = struct.unpack("<III", f.read(12))
        if ctx != 512 or not 1 <= n <= 128:
            raise ValueError("expected 512-position windows")
        ids = struct.unpack(f"<{ctx*n}I", f.read(4*ctx*n))
    if max(ids) >= vocab:
        raise ValueError("unexpected BOS or token ID")
    return ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logits", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(extract(args.logits)) + "\n", encoding="utf8")
