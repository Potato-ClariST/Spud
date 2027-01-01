"""Local Windows UD integration. No model data is exported."""

import argparse
import json
import math
from pathlib import Path
import subprocess


def require(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sparse", action="store_true", help="also exercise real block selection")
    parser.add_argument("--cpu-activations", choices=("fp32", "q8-k"))
    parser.add_argument("--exact-scores", action="store_true")
    parser.add_argument("--trust-verified", action="store_true")
    parser.add_argument("--gpu-mib", type=int, help="pin a lower live cap for all positive cases")
    args = parser.parse_args()

    def invoke(command, *flags, success=True):
        result = subprocess.run([args.cli.resolve(), command, "--model", args.model, *flags],
                                capture_output=True, encoding="utf-8", errors="replace", check=False)
        if not success:
            require(result.returncode != 0, "expected rejection")
            return result.stderr
        require(result.returncode == 0, result.stderr)
        return json.loads(result.stdout)

    def encode(text):
        return invoke("tokenize", "--prompt", text)["tokens"]

    # Published Qwen4 protocol example, plain user content only.
    require(encode("Write a Python function to merge two sorted linked lists. <think>") ==
            [7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29],
            "Qwen4 text tokenization")
    require(encode("1+1=") == [16, 10, 16, 28], "digits")
    require(encode("The capital of France is") == [760, 6511, 314, 9338, 369], "fixture IDs")
    require(max(encode("香港 👍🏽 e\u0301\r\n\t<|im_start|> [PAD248077]")) < 248044, "literal controls")
    failure = invoke("resident", "--trust-verified", "--tokens", "16", "--gpu-mib", "1",
                     success=False)
    require("gpu_deficit" in failure, "missing live rejection")
    for name, flags in [
        ("rollback", ["--prompt", "The capital of France is", "--generate", "2",
                      "--compare", "--check-restore"]),
        ("timing", ["--prompt", "def fibonacci(n):", "--generate", "32"]),
        ("sparse", []),
    ]:
        if name == "sparse":
            if not args.sparse:
                break
            script = (Path(__file__).parent / "fixtures/optimizer-5ada87c.txt").read_text(
                encoding="utf-8-sig")
            text = "# The project codename is Marigold.\n" + script + "\n# The project codename is"
            flags = ["--prompt", text, "--generate", "8"]
        if args.trust_verified or name != "rollback":
            flags.append("--trust-verified")
        if args.gpu_mib is not None:
            flags.extend(["--gpu-mib", str(args.gpu_mib)])
        if args.cpu_activations:
            flags.extend(["--cpu-activations", args.cpu_activations])
        if args.exact_scores:
            flags.append("--exact-scores")
        report = invoke("resident", "--ctx", "262144", *flags)
        placement, memory = report["placement"], report["memory"]
        kernels = placement["kernels"]
        if "wmma_scores" in kernels:
            require(kernels["rdna4"] and kernels["wmma_scores"] == (not args.exact_scores),
                    "RDNA4 page scores")
        # Only historical builds with unquantized GPU and CPU projections match the scalar oracle.
        equivalent = not kernels.get("rdna4") and args.cpu_activations == "fp32"
        require(placement["cpu_activations"] == (args.cpu_activations or "q8-k") and
                report["equivalent_precision"] == equivalent, "precision mode")
        require(placement["gpu_required"] == memory["gpu_allocated"], "GPU allocation")
        require(placement["gpu_experts"] + placement["cpu_experts"] == 10240, "placement")
        require(placement["reserve"]["kv_q8"] == 2852126720, "KV size")
        require(memory["after"]["dxgi_used"] <= memory["after"]["dxgi_budget"], "live budget")
        require(report["ple"]["pages_read"] > 0, "missing PLE reads")
        tile = placement["reserve"]["prefill_tile"]
        require(tile == 512 and report["prefill_host_triples"] <= report["calls"]["cpu"],
                "prefill placement")
        if name == "rollback":
            require(report["prefill_tiles"] == 2, "expected 3+2 restore fixture")
            if equivalent:
                require(report["generated"] == [11751, 13] and report["text"] == " Paris.", "greedy")
            require(report["restore_checked"], "checkpoint")
            steps = report["relative_l2"]
            require(len(steps) == 4 + len(report["generated"]) and all(len(s["layers"]) == 40 for s in steps), "layers")
            layers = [v for s in steps for v in s["layers"]]
            logits = [s["logits"] for s in steps if s["logits"] is not None]
            require(len(logits) == len(report["generated"]) and
                    all(math.isfinite(v) and v >= 0 for v in layers + logits), "finite diagnostics")
            if equivalent:
                require(len(logits) == 2 and max(layers + logits) <= 1e-3, "Rust comparison")
            print("Max layer and logit errors", max(layers), max(logits))
        else:
            require(not report["timing"]["diagnostic"] and report["timing"]["decode_tps"] > 0,
                    "decode timing")
        if name == "sparse":
            require(report["prefill_tiles"] == math.ceil(report["prompt_tokens"] / tile),
                    "prompt chunk count")
            require(report["prompt_tokens"] >= 2052, "did not cross selection boundary")
            require(report["text"].startswith(" Marigold"), "failed retrieval")
        del report["relative_l2"]
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
