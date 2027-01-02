"""Deterministic screenshot probes on the actual Muse HIP service.
Requires Pillow, Windows fonts, a Muse GGUF and its matching projector.
"""
import argparse
import base64
import io
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from muse.serve import command, open_worker, request


def panel(code, side, full_hd=False):
    frame = Image.new("RGB", (840, 280), "#eceff3")
    draw = ImageDraw.Draw(frame)
    font = ImageFont.truetype("arialbd.ttf", 68)
    draw.text((420, 74), code, "black", font, anchor="mm")
    for x, name in [(208, "left"), (632, "right")]:
        draw.rectangle((x-152, 145, x+152, 246),
                       "blue" if side == name else "red")
    if full_hd:
        canvas = Image.new("RGB", (1920, 1080), "white")
        canvas.paste(frame, (540, 400))
        frame = canvas
    data = io.BytesIO()
    frame.save(data, "PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    return dict(type="image_url", image_url=dict(url=url))


def main():
    parser = argparse.ArgumentParser()
    for key in ("cli", "model", "mmproj"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--full-hd", action="store_true")
    args, extra = parser.parse_known_args()
    cmd = command(args.cli, args.model, "--mmproj", args.mmproj, "--ctx", "65536", *extra)
    folder = Path("target") / ("muse-vision-" + str(time.time_ns()))
    with open_worker(cmd, folder) as worker:
        for code, side in (("7352", "left"), ("9846", "right")):
            prompt = "Read the number. Which side is the blue button on? Answer with the number and left or right only."
            body = request(prompt, limit=256)
            body["reasoning_effort"] = "low"
            body["messages"] = [dict(role="user", content=[
                panel(code, side, args.full_hd), dict(type="text", text=prompt)])]
            result = worker.http("/v1/chat/completions", body)
            answer = result["choices"][0]["message"]["content"].strip().lower()
            print(code, side, repr(answer), result["usage"]["prompt_tokens"], flush=True)
            assert code in answer and side in answer and (
                "right" if side == "left" else "left") not in answer


if __name__ == "__main__":
    main()
