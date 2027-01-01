"""Build a separate runtime for direct Q8 and opt-in expert FP16 paths."""
import argparse
import json
from pathlib import Path

import direct_prefill
import extra_prefill
from replay import sha


def stage(dst):
    if dst.exists() or not dst.resolve().is_relative_to(Path("target").resolve()):
        raise ValueError("use a new staging directory beneath target")
    direct_prefill.stage(dst)
    extra_prefill.extend(dst)
    manifest=json.loads((dst/"experiment-sha.json").read_text())
    for name,digest in manifest.items():
        if sha(dst/name)!=digest:
            raise ValueError("review changed source "+name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dst",type=Path)
    stage(p.parse_args().dst)
