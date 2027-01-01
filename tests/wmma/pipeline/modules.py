"""Compare AMD code-object sections and check the exact bytes in a Windows executable."""
import argparse
import hashlib
import struct
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from replay import load, sha
from report import write


def sections(blob):
    if blob[:6] != b"\x7fELF\x02\x01":
        raise ValueError("expected little-endian ELF64")
    head, = struct.unpack_from("<Q",blob,40)
    size, count, strings = struct.unpack_from("<HHH",blob,58)
    parts = [struct.unpack_from("<IIQQQQ",blob,head+i*size) for i in range(count)]
    names = parts[strings][4]
    for ix, kind, flags, _, offset, n in parts:
        if kind in (0, 8):
            continue
        name = blob[names+ix:].split(b"\0")[0].decode()
        data = blob[offset:offset+n]
        if len(data) != n:
            raise ValueError("out of bounds")
        yield name, (len(data), flags, hashlib.sha256(data).hexdigest())


def check(folder, compiled=None):
    exe = folder/"spud-pipeline.exe"
    binary = exe.read_bytes()
    original, = Path("target/direct/release/build/spud").glob("*/out/kernels.hsaco")
    images = compiled or folder/"linked"
    checked, detail = [], []
    extra=[unit for unit in ("routed","hcdown") if (images/(unit+".hsaco")).exists()]
    for unit in ["kernels","gqa16","mmq","quants","vision","pipeline"] + extra:
        name = unit+".hsaco"
        actual = (images/name).read_bytes()
        old = original.parent/name
        same_image = old.exists() and actual == old.read_bytes()
        checked.append(dict(module=unit, exe_sha256=sha(exe), sha256=sha(images/name),
                            occurrences=binary.count(actual), original_sha256=sha(old) if old.exists() else None,
                            same_image=same_image if old.exists() else None))
        if not old.exists():
            continue
        parts = dict(sections(actual))
        for part,(size,flags,digest) in sections(old.read_bytes()):
            n, mask, current = parts[part]
            detail.append(dict(module=unit, section=part, size=size, current_size=n,
                               reference_sha256=digest, current_sha256=current, flags=flags,
                               same=(digest,flags)==(current,mask)))
    write(folder/"embedded.csv",checked)
    write(folder/"sections.csv",detail)
    changes = [row for row in detail if not row["same"]]
    print("Changed sections",sorted({x["section"] for x in changes}), "embedded",
          [(x["module"],x["occurrences"]) for x in checked])
    if (any(x["occurrences"] != 1 for x in checked) or
            any(x["section"] not in (".dynsym",".dynstr",".strtab",".gnu.hash",".hash",".relro_padding")
                for x in changes) or (not compiled and any(x["same_image"] is False for x in checked))):
        raise ValueError("inspect code or linked object mismatch")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--diagnostic-objects",type=Path)
    a=p.parse_args()
    check(a.folder,a.diagnostic_objects)
