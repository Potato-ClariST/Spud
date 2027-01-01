"""Opt-in local UD-IQ4_XS + Q8 PLE check. Never writes weights or layer data."""

import argparse
import json
import math
from pathlib import Path
import subprocess


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()

    def run(command, *flags, fits=True):
        result = subprocess.run(
            [args.cli.resolve(), command, "--model", args.model, *flags],
            stdout=subprocess.PIPE, encoding="utf-8", check=False,
        )
        require((result.returncode == 0) == fits, f"unexpected {command} exit status")
        return json.loads(result.stdout)

    # Pin the v0.1.0 capacity for this historical expert count. Automatic
    # placement and capacity boundaries are covered in tests/p1/plan.py.
    base = ["--json", "--ctx", "262144", "--simulate-host-mib", "32768"]
    hybrid = run("plan", *base, "--simulate-gpu-mib", "16384", "--gpu-mib", "14336", "--threads", "8")
    require(hybrid["fits"] and hybrid["placement"]["gpu_experts"] == 5341, "hybrid plan")
    require(hybrid["placement"]["reserve"]["kv_q8"] == 2852126720, "Q8 KV")
    require(hybrid["weights"]["ple_on_disk"] == 21845823488, "expected Q8 PLE")
    full = run("plan", *base, "--simulate-gpu-mib", "32768")
    require(full["fits"] and full["placement"]["cpu_experts"] == 0, "resident plan")
    small = run("plan", *base, "--simulate-gpu-mib", "4096", fits=False)
    require(not small["fits"] and small["ctx"] == 262144, "failed plan changed context")
    require(small["placement"]["gpu_deficit"] > 0, "missing deficit")
    smaller = small["alternatives"][0]["ctx"]
    retry = run("plan", "--simulate-host-mib", "32768", "--simulate-gpu-mib", "4096",
                "--ctx", str(smaller))
    require(retry["fits"] and 0 < smaller < 262144, "infeasible alternative")

    live = run("plan", "--ctx", "262144", "--json")
    print(json.dumps(live), flush=True)
    # Tokens are explicit so changes to a future prompt encoder cannot mask
    # changes to the graph. Verify the pair fully on the first invocation.
    cases = [
        ("1+1=", [16, 10, 16, 28], [17], "2"),
        ("The capital of France is", [760, 6511, 314, 9338, 369], [11751, 13], " Paris."),
        ("The capital of France is Paris. The capital of Germany is",
         [760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369], [19241], " Berlin"),
    ]
    for index, (label, prompt, expected, text) in enumerate(cases):
        report = run("decode", "--tokens", ",".join(map(str, prompt)),
                     "--generate", str(len(expected)), "--backend", "compare",
                     *(["--trust-verified"] if index else []))
        require(report["generated"] == expected and report["text"] == text, label)
        steps = report["relative_l2"]
        require(len(steps) == len(prompt) + len(expected) - 1, "missing steps")
        for i, step in enumerate(steps):
            require(len(step["layers"]) == 40, "missing layer")
            require((step["logits"] is None) == (i < len(prompt) - 1), "missing logits")
        layers = [e for step in steps for e in step["layers"]]
        logits = [step["logits"] for step in steps if step["logits"] is not None]
        require(all(math.isfinite(e) and 0 <= e <= 1e-3 for e in layers + logits), "error bound")
        print(json.dumps(dict(prompt=label, generated=expected, text=text, comparisons=len(layers),
                              max_layer_error=max(layers), max_logit_error=max(logits))), flush=True)


if __name__ == "__main__":
    main()
