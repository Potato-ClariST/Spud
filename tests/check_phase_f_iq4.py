"""Single IQ4_XS Rust 70K smoke, including a cache retry in each mode."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import check_dynamic_experts as rust
from bench_phase_f import GATE
from bench_sources import COMMON, record, recorded_kernels, require, require_recorded, server

EXPECTED = "08e4d1ad02606638bfb1a926203d98fc11b892575c6b5d05feeda81465b563fa"


def run(args, plain):
    mode = "plain" if plain else "mtp-2"
    folder = args.out / mode
    folder.mkdir()
    log = folder / "worker.log"
    flags = COMMON.copy()
    flags[flags.index("--gpu-experts") + 1] = str(args.gpu_experts)
    flags[flags.index("--prefill-chunk") + 1] = "8192"
    cmd = [args.cli, "serve", "--port", "0", "--model", args.pack, *flags, *GATE, "--gpu-sampling",
           *recorded_kernels(args.cli)]
    if not plain:
        cmd += ["--mtp-2", "--mtp-adaptive-vocab", "--replay-delta", "--window-cache"]
    with patch.dict(os.environ, LOCALAPPDATA=str(folder.resolve())), server(cmd, log) as (port, key):
        with patch.dict(os.environ, SPUD_API_KEY=key):
            opts = argparse.Namespace(plain=plain, log=log, port=port)
            body = rust.request(rust.FIXTURE)
            warm = dict(body, max_tokens=4096, messages=[dict(role="user", content=(
                "Count from 1 to 100 in ascending order as a single line of numbers separated by a comma and a space. "
                "Output only the numbers and separators."))])
            rust.replay(opts, warm, control=True)
            rows = []
            for cached in (0, 69998):
                response = rust.replay(opts, body)
                m = record(log, "Metrics ")
                require(m["cached"] == cached and m["prompt"] == 69999 and m["generated"] == 3444
                        and response["answer_sha256"] == EXPECTED, "IQ4_XS answer drift")
                require(m["min_host_free"] >= m["host_headroom"] == 2048 << 20 and m["min_dxgi_margin"] > 0
                        and m["startup_min_gpu_gb_s"] >= 400, "memory or bandwidth guard")
                require(m["gpu_experts"] == args.gpu_experts and m["prefill_tile"] == 8192
                        and m["gpu_sampling"], "unexpected placement or sampling")
                if not plain:
                    require(m["delta_reclaimed_bytes"] > 0 and m["window_cache"]["hits"] > 0, "inactive option")
                data = {k: m[k] for k in ("cached", "generated", "ttft_s", "decode_tps", "total_s",
                                         "mapped_bytes", "startup_min_gpu_gb_s")}
                data.update(mode=mode, sha256=EXPECTED, prefill_tps=response["timings"]["prefill_tps"])
                rows.append(json.dumps(data))
            require_recorded(log)
            print(*rows, sep="\n", flush=True)
            with (args.out / "runs.jsonl").open("a", encoding="utf8") as stream:
                print(*rows, sep="\n", file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cli", "pack", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--gpu-experts", type=int, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    os.environ["PATH"] = os.environ["SYSTEMROOT"] + "/System32"
    for key in ("HIP_PATH", "ROCM_PATH", "VIRTUAL_ENV", "SPUD_API_KEY", "GPU_RESOURCE_CACHE_SIZE"):
        os.environ.pop(key, None)
    for plain in (False, True):
        run(args, plain)
