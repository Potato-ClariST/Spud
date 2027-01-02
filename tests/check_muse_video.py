"""Check the Muse temporal projector and pair ordering against a local HIP service."""
import argparse
import base64
import io
from pathlib import Path
import time

from PIL import Image
from muse.serve import command, open_worker, request


def frame(color):
    buf = io.BytesIO()
    Image.new("RGB", (168, 112), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser()
    for key in ("cli", "model", "mmproj"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    folder = Path("target") / ("video-probe-" + str(time.time_ns()))
    print(folder, flush=True)
    cmd = command(args.cli, args.model, "--mmproj", args.mmproj, "--ctx", "65536")
    with open_worker(cmd, folder) as worker:
        assert worker.http("/v1/models")["data"][0]["video_frames"]
        video = dict(type="video_frames", fps=2, frames=[frame("red"), frame("blue")])
        body = request("unused", limit=256)
        body["reasoning_effort"] = "low"
        body["messages"] = [dict(role="user", content=[video, dict(type="text",
            text="What colors appear in the video, in time order? Answer with the two colors only.")])]
        for fps in (0, -1, 61):
            video["fps"] = fps
            worker.http("/v1/chat/completions", body, code=400)
        video["fps"] = 2
        for first, last in (("red", "blue"), ("blue", "red")):
            video["frames"] = [frame(first)] * 2 + [frame(last)] * 2
            reply = worker.http("/v1/chat/completions", body)
            answer = reply["choices"][0]["message"]["content"].lower()
            print(first, last, repr(answer), reply["usage"]["prompt_tokens"], flush=True)
            assert 0 <= answer.find(first) < answer.find(last)


if __name__ == "__main__":
    main()
