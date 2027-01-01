"""Stage the guarded shape adapter without modifying either source header."""

import argparse
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[3] / "crates/spud/kernels/shared/gqa"


def guarded(gqa: str, ops: str) -> tuple[str, str]:
    """Stage the canonical half transpose once for both dense and listed readers."""
    if (gqa.count(" H safe_transpose(") != 1 or " H safe_transpose(" in ops or
            "H v[2][2]" not in gqa or "H vt=safe_transpose(" not in gqa or
            "safe_transpose(b[i],identity,ordinary)" not in ops):
        raise ValueError("unprotected shared attention source")
    return gqa, ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    original = [(SOURCE / name).read_text(encoding="utf8") for name in ("gqa.hpp", "ops.hpp")]
    staged = guarded(*original)
    args.destination.mkdir(parents=True, exist_ok=False)
    (args.destination / "gqa.hpp").write_text("\n".join(staged), encoding="utf8")


if __name__ == "__main__":
    main()
