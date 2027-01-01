"""Create a deterministic code fixture crossing both local ring boundaries."""
import argparse
import json
import subprocess
from pathlib import Path


def ids(cli, model, text):
    data = subprocess.check_output([cli, "-m", model, "-p", text, "--ids", "--no-escape",
                                    "--no-parse-special"], stderr=subprocess.DEVNULL)
    return json.loads(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("tokenizer", "model", "output"):
        ap.add_argument("--" + flag, type=Path, required=True)
    args = ap.parse_args()
    archive = "".join(f"const VALUE_{i:03}: usize = {i*i};\n" for i in range(480))
    suffix = ids(args.tokenizer, args.model, "\nfn main() {\n    println!(\"Hello, world!\");\n")[1:]
    tokens = ids(args.tokenizer, args.model, archive)[:4098-len(suffix)] + suffix
    if len(tokens) != 4098 or tokens[0] != 200000:
        raise ValueError("unexpected fixture geometry")
    args.output.write_text(" ".join(map(str, tokens)), encoding="ascii")


if __name__ == "__main__":
    main()
