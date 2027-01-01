"""First-start integration check for an unconfigured Nano or Muse text model."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from bench_spud_long import measure, startup, check_mode
from muse.serve import command, open_worker, require


def run(cli, model, family, out):
    cmd = command(str(cli), str(model), "--tune-on-start")
    # open_worker makes a new directory and points only this process tree's
    # LOCALAPPDATA there, so existing profiles cannot satisfy this test.
    with open_worker(cmd, out) as w:
        log = w.log.read_text(encoding="utf8", errors="replace")
        require("No matching placement" in log, "expected automatic first-start tuning")
        files = list((out / "Spud" / "profiles" / "v2").glob("*.json"))
        require(len(files) == 1, "missing or unexpected profiles")
        saved = json.loads(files[0].read_bytes())
        result, answer = measure(w, family, dict(
            model="spud", temperature=0, seed=42, max_tokens=256, reasoning_effort="low",
            stream=True, stream_options=dict(include_usage=True, include_timings=True, live_timings=True),
            messages=[dict(role="user", content="Return just the result of 9 + 4 as a number.")]))
        require(result["finish"] == "stop" and answer.strip() == "13", "unexpected answer")
    env = dict(os.environ, LOCALAPPDATA=str(out.resolve()))

    def query(action, *flags):
        return json.loads(subprocess.check_output([cli, action, "--model", model, *flags], env=env))

    shown = query("optimize", "--show")
    startup(w, family, shown)
    check_mode(result["worker"], family, shown["speculation"], shown)
    require(all(saved[k] == shown[k] for k in ("settings", "profile_key", "speculation")), "saved profile changed")
    tile = 512 if shown["settings"]["prefill_chunk"] != 512 else 1024
    override = query("plan", "--json", "--prefill-chunk", str(tile))
    require(override["profile_status"] == "overridden" and override["prefill_chunk"] == tile,
            "explicit tile lost")
    require(query("plan", "--json", "--no-profile")["profile_status"] == "disabled", "profile not disabled")
    print(model.name, shown["speculation"], shown["settings"], "applied, overridden, disabled")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cli", "model", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--family", required=True, choices=["Dense", "NemoChonk"])
    args = parser.parse_args()
    run(args.cli, args.model, args.family, args.out)
