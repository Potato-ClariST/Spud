"""Rebuild only the two prompt reuse call sites in a fresh private tree.

The original pipeline tree and every measured tree are read-only references.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import apply


def compare():
    target = apply.ROOT / "target"
    reference = target / "lab-pipeline-p3/crates/spud"
    records = []
    with TemporaryDirectory(dir=target, prefix="lab-shared-check-") as temp:
        stage = Path(temp) / "crates/spud"
        for name in (apply.LINEAR, apply.LAYER):
            path = stage / name
            path.parent.mkdir(exist_ok=True, parents=True)
            copyfile(reference / name, path)
        rebuilt = apply.stage(stage)
        for tag in ("s2", "s3", "s4"):
            measured = target / ("lab-shared-" + tag) / "crates/spud"
            for name, digest in rebuilt.items():
                original = (measured / name).read_bytes()
                if original != (stage / name).read_bytes() or sha256(original).hexdigest() != digest:
                    raise ValueError(f"staged code differs from {tag}/{name}")
                records.append(dict(tag=tag, source=name, bytes=len(original),
                                    sha256=digest, identical=True))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = compare()
    with args.output.open("w", encoding="utf8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "same staged Rust files")
