"""Check local P0 state bytes offline. Only the manifest belongs in source control."""
import argparse
import hashlib
import json
from pathlib import Path


STATE = ("history", "recurrence", "convolution", "pending", "active_kv", "completed_index",
         "selection", "router_scores", "route_ids", "logits")


def digests(report):
    layers = report["first_decode_layer_residuals_sha256"]
    if (report["schema"] != 1 or report["fixture"] != "rdna4_restore_across_sparse_boundary"
            or len(layers) != 40 or set(report["state_sha256"]) != set(STATE)
            or report["prefix_tokens"] != 2049 or report["decode_tokens"] != 4):
        raise ValueError("unexpected replay fixture or incomplete snapshot")
    for name in ("prefix_ids", "input_ids", "predicted_ids"):
        yield name, report[name + "_sha256"]
    for i, digest in enumerate(layers):
        yield f"layer_{i:02}", digest
    for name in STATE:
        yield name, report["state_sha256"][name]


def verify(folder, expected=None):
    report = json.loads((folder / "manifest.json").read_bytes())
    files = dict(digests(report))
    for name, digest in files.items():
        with (folder / f"{name}.bin").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"raw bytes differ from local manifest: {name}")
    if expected is not None:
        baseline = dict(digests(expected))
        changed = [name for name, digest in files.items() if digest != baseline[name]]
        hashes = {"first_decode_layer_residuals_sha256", "state_sha256",
                  "input_ids_sha256", "predicted_ids_sha256", "prefix_ids_sha256"}
        metadata = [k for k in (set(expected) | set(report)) - hashes
                    if k not in expected or k not in report or expected[k] != report[k]]
        if changed or metadata:
            raise ValueError("baseline differs: " + ", ".join(sorted(metadata) + changed))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", type=Path, help="compare to a published baseline")
    mode.add_argument("--out", type=Path, help="create a new digest-only baseline")
    args = parser.parse_args()
    try:
        expected = json.loads(args.check.read_bytes()) if args.check else None
        report = verify(args.folder, expected)
        if args.out:
            with args.out.open("xb") as out:
                out.write((json.dumps(report, sort_keys=True, indent=2) + "\n").encode())
        print("Verified 40 layer residuals, 3 token sequences and 10 state files")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
