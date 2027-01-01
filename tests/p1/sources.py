"""Compare one direct GGUF to its v2 reference in the frozen planner matrix."""
from argparse import ArgumentParser
from pathlib import Path
import json
import uuid

from plan import Case, cases, run, require


def compare(cli, pack, gguf, mixed=False):
    env = "sources-" + uuid.uuid4().hex
    rows = []
    matrix = list(cases())
    if mixed:
        matrix.append(Case("mixed-256k", host=65536, experts=2370, tile=4608))
    for c in matrix:
        try:
            reference = run(cli, pack, c, env, matched=mixed)
            direct = run(cli, gguf, c, env, ple=pack.with_suffix(".spudple"), matched=mixed)
            if mixed and c.dedicated:
                require(direct["explanation"]["preflight"] == reference["explanation"]["preflight"],
                        "different mixed-quant rejection")
                print(c.name, "matched rejection, evaluating additional mixed case", flush=True)
                continue
            for key in ("graph_sha256", "weights", "budget", "placement", "memory_audit",
                        "diagnostics", "speculation", "fits", "kv_k", "kv_v", "ctx", "threads",
                        "prefill_chunk", "ple_queue_depth"):
                require(reference[key] == direct[key], f"{c.name} differs in {key}")
            require(direct["explanation"]["pack"]["format"] == "GGUF", "wrong reader")
            rows.append(dict(case=c.name, fits=direct["fits"],
                             gpu=direct["placement"]["gpu_required"],
                             host=direct["placement"]["host_required"]))
            print(c.name, "matched", flush=True)
        except Exception as error:
            raise RuntimeError(f"failed at {c.name}") from error
    require(len(rows) == 20, "unexpected test matrix")
    return rows


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("cli", "pack", "gguf", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--mixed", action="store_true", help="use mixed K-quant v2 capacity outcomes")
    args = parser.parse_args()
    result = compare(args.cli, args.pack, args.gguf, args.mixed)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
