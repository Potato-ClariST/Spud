"""Replay compact scale layouts using the same V1 and linked controls."""
import argparse
from pathlib import Path

import weave

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--module", type=Path, required=True, help="Build-Packed output directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gguf-py", type=Path, default=Path("F:/AI/llama.cpp/gguf-py"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    # The candidate list is local to this process. All timing, guards and
    # linked controls are shared with the permutation replay.
    weave.ORDERS = ("exact", "lean", "packed", "packed_lean")
    weave.main(args.root.resolve(), args.module.resolve() / "module", args.out.resolve(),
               args.gguf_py, args.dry_run)
