"""Export matched serial/fused and generic/specialized projection batch timings."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

from allocations import require


def read_windows(lines):
    seen = set()
    for line in lines:
        match = re.search(r'(conv_unit|window "window_q8_(\w+)" (\d+)) (\d+) ns (\[.+\])$', line)
        if not match:
            continue
        _, kernel, rows, width, data = match.groups()
        times = json.loads(data)
        require(len(times) == (4 if kernel else 2)
                and all(type(t) is int and t > 0 for t in times), "invalid batch medians")
        width = int(width)
        require(2 <= width <= (4 if kernel else 8), "invalid column count")
        key = (kernel, rows, width)
        require(key not in seen, "duplicate shape")
        seen.add(key)
        if kernel:
            cols = {"hc_down": 8192, "hc_up": 256}.get(kernel)
            if cols is None:
                require(re.fullmatch(r"k[1-9]\d*", kernel), "unknown projection shape")
                cols = int(kernel[1:])
            threads = (32, 64, 128)
        else:
            cols, rows = "", ""
            threads = (128,)
        for block, elapsed in zip(threads, times[1:], strict=True):
            yield dict(kernel="window_q8_" + kernel if kernel else "window_conv_unit",
                       inputs=cols, outputs=rows, columns=width, threads=block,
                       control_ns=times[0], trial_ns=elapsed,
                       elapsed_change_pct=round(100 * (elapsed / times[0] - 1), 3))
    require(seen, "no kernel measurements")
    for kernel, rows, _ in seen:
        require(all((kernel, rows, n) in seen for n in range(2, 5 if kernel else 9)),
                "incomplete width sweep")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    records = []
    for log in args.logs:
        with log.open(encoding="utf-8") as file:
            lines = file.read().splitlines()
        if not any(line.startswith("test result: ok.") for line in lines) or any(
                line.startswith("test result: FAILED.") for line in lines):
            parser.error(f"missing successful test result in {log}")
        records.extend(dict(run=log.stem, **row) for row in read_windows(lines))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
