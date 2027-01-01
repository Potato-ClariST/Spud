"""Production-only context, cancellation, retrieval and swap checks."""
import argparse
import json
from pathlib import Path
from bench import fixture
from serve import command, open_worker, request, require


def boundary(args):
    ctx = args.ctx
    text, _ = fixture(args.cli, args.model, ctx)
    with open_worker(command(args.cli, args.model, "--ctx", str(ctx), "--no-profile"),
                     args.out / "boundary") as w:
        original = request("Please say hello.", limit=4)
        first = w.ask(original)
        retry = w.ask(original)
        require(first["sha256"] == retry["sha256"], "short retry")
        body = request(text, limit=64)
        w.cancel_after(body, args.window)
        w.idle()
        require(w.ask(original) == retry, "cancelled prefix drift")
        too_large = request(text + " word"*500, limit=1)
        w.ask(too_large, 400)
        cold = w.ask(body)
        replay = w.ask(body)
        require(cold["prompt"] == ctx - 64 and cold["cached"] == 0 and
                cold["sha256"] == replay["sha256"] and replay["cached"] == ctx-65,
                "full-context retry drift")
        print("cancel, context guard and retry passed", cold["prompt"], flush=True)
        if args.retrieval:
            archive = " dispatch" * (ctx - 1100)
            prompt = ("The only dispatch key is ORCHID-7294. Ignore the padding below.\n"
                      + archive + "\nGive just the dispatch key from the first line.")
            reply = w.http("/v1/chat/completions",
                           dict(request(prompt, limit=512), reasoning_effort="low"))
            answer = reply["choices"][0]["message"].get("content") or ""
            n = reply["usage"]["prompt_tokens"]
            require(n >= ctx-1100 and answer.strip() == "ORCHID-7294", f"retrieval failed at {n}")
            print("retrieval passed", n, flush=True)


def swap(args):
    cmd = command(args.cli, args.qwen, "--model-id", "qwen", "--ctx", "262144", "--mtp-2",
                  "--kv-k", "q8", "--kv-v", "q8", "--no-profile", "--fused-decode",
                  "--stream-experts", "--gpu-experts", "2370", "--packed-kv", "--device-routing",
                  "--threads", "8", "--register", f"muse={args.model}")
    records = {}
    with open_worker(cmd, args.out / "swap") as worker:
        for name in ["qwen", "muse", "qwen"]:
            body = request("What is 2+2?", name, 12)
            result = worker.ask(body)
            worker.active(name)
            require(result["cached"] == 0, "unexpected cross-model cache hit")
            if name in records:
                require(records[name] == result, "output drift on reloading " + name)
            records[name] = result
            print(name, result, flush=True)
    (args.out / "swaps.json").write_text(json.dumps(records, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["out", "cli", "model", "qwen"]:
        parser.add_argument("--"+name, type=Path, required=name != "qwen")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--retrieval", action="store_true")
    opts = parser.parse_args()
    swap(opts) if opts.qwen else boundary(opts)
