"""Sync exact package versions, licences and source identities from locked Cargo metadata."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "third_party/rust-dependencies.tsv"


def index():
    data = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--all-features",
         "--filter-platform", "x86_64-pc-windows-msvc"], cwd=ROOT))
    rows = ["name\tversion\tlicense\tsource"]
    for package in sorted(data["packages"], key=lambda p: (p["name"], p["version"])):
        if not package["license"]:
            raise ValueError(f"Missing licence for {package['name']}")
        rows.append("\t".join([package["name"], package["version"], package["license"],
                               package["source"] or "workspace"]))
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = index()
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != result:
            raise SystemExit("Stale Cargo licence index")
    else:
        OUTPUT.write_bytes(result.encode())
