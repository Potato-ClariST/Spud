"""Deterministic English, Traditional Chinese, source and structured data."""
import sys
from pathlib import Path


def corpus():
    root = Path(__file__).resolve().parents[2]
    documents = ["README.md", "README.zh-HK.md", "crates/spud-format/src/layout.rs",
                 "tests/muse/quality.py"]
    if "--continuous" in sys.argv:
        for name in documents:
            yield (root / name).read_text(encoding="utf8")[:2800] + "\n\n"
        return
    for start in range(0, 3000, 180):
        for name in documents:
            text = (root / name).read_text(encoding="utf8")
            yield text[start:start+180] + "\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_bytes("".join(corpus()).encode("utf8"))
