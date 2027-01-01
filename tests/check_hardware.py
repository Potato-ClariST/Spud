"""Check live HIP detection and profile identity on an optional second volume."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main(args):
    def probe(*argv):
        return json.loads(subprocess.check_output([args.cli, *argv, "--json"]))

    def plan(path):
        return probe("plan", "--model", path, "--ctx", "65536")

    first = plan(args.model)
    info = probe("hardware", "--model", args.model)
    assert info["device_supported"] and info["hardware"] == first["hardware"]
    assert info["pack"]["rdna4_device_routing"] and info["pack"]["mtp"]
    assert info["pack"]["ple"] == first["weights"]["ple_encoding"]
    assert not info["pack"]["payloads_verified"] and info["execution"] == "untested"
    assert probe("hardware")["hardware"]["gpu"] == info["hardware"]["gpu"]
    assert first["profile_key"] == plan(args.model)["profile_key"]
    assert first["hardware"]["storage"]["ple"]["page_io"]
    assert first["hardware"]["gpu"]["display_driver"]
    print("Hardware, storage, live plan and stable key passed", flush=True)
    if args.other_volume:
        with tempfile.TemporaryDirectory(dir=args.other_volume) as tmp:
            other = Path(tmp) / "copy.spud"
            for ext in (".spud", ".spudple"):
                shutil.copyfile(args.model.with_suffix(ext), other.with_suffix(ext))
            second = plan(other)
            assert first["hardware"]["storage"] != second["hardware"]["storage"]
            assert first["profile_key"] != second["profile_key"]
            assert plan(args.model)["profile_key"] == first["profile_key"]
            print("Second volume changed the profile key and the original key was preserved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=ROOT / "target/release/spud.exe")
    parser.add_argument("--other-volume", type=Path, help="Temporary directory on a second volume with room for a full pair")
    with tempfile.TemporaryDirectory() as local:
        os.environ["LOCALAPPDATA"] = local
        main(parser.parse_args())
