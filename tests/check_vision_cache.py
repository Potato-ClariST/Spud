"""Verify previous-turn reuse and ordering with a Muse or Nano projector."""
import argparse
import time
from pathlib import Path
from check_muse_vision import panel
from muse.serve import command, open_worker, request


def main():
    parser = argparse.ArgumentParser()
    for key in ("cli", "model", "mmproj"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    folder = Path("target") / ("cache-probe-" + str(time.time_ns()))
    cmd = command(args.cli, args.model, "--mmproj", args.mmproj, "--ctx", "65536")
    a, b = panel("7352", "left"), panel("9846", "right")
    with open_worker(cmd, folder) as worker:
        for images, hits, code in (([a], 0, "7352"), ([a, b], 1, "9846"),
                                   ([b, a], 2, "7352"), ([b], 1, "9846"),
                                   ([a], 0, "7352")):
            body = request("unused", limit=256)
            body["reasoning_effort"] = "low"
            body["messages"] = [dict(role="user", content=images + [
                dict(type="text", text="Read the number in the LAST image. Reply only with the number.")])]
            start = time.monotonic()
            response = worker.http("/v1/chat/completions", body)
            answer = response["choices"][0]["message"]["content"]
            reports = [s for s in worker.log.read_text().splitlines()
                       if s.startswith("Vision projections reused")]
            print(reports[-1], repr(answer), round(time.monotonic() - start, 2), flush=True)
            assert reports[-1] == f"Vision projections reused {hits} of {len(images)}"
            assert code in answer


if __name__ == "__main__":
    main()
