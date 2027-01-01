"""Compare matched fixed-route GPU kernel samples from device_routed_decode."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

from allocations import require


def read_samples(lines):
    groups = {}
    for line in lines:
        if "fixed_route {" not in line:
            continue
        row = json.loads(line.partition("fixed_route ")[2])
        key = tuple(row[k] for k in ("gate", "down", "width", "tier", "unique", "mapped"))
        kernels = row["kernels_us"]
        names = [name for name, _ in kernels]
        require(len(names) == 4 and names[0] == "window_groups" and names[1].startswith("window_gu")
                # Logs from before the models shared the activation have its old name.
                and names[2] in ("pack_glu", "decode_swiglu_pack") and names[3].startswith("window_down"),
                "unexpected dispatch sequence")
        values = [us for _, us in kernels]
        require(all(math.isfinite(us) and us >= 0 for us in values)
                and min(values[1], values[3]) > 0, "invalid GPU duration")
        samples = groups.setdefault(key, {})
        require(row["sample"] not in samples, "duplicate fixed-route sample")
        samples[row["sample"]] = values + [sum(values)]
    expected = {(gu, down, width, tier, unique, mapped)
                for gu, down in (("IQ4_XS", "Q4_K"), ("Q4_K", "Q5_K"), ("Q5_K", "Q6_K"))
                for width, unique, mixed in ((2, 13, 4), (4, 20, 5))
                for tier, mapped in (("vram", 0), ("mixed", mixed), ("mapped", unique))}
    require(groups.keys() == expected, "fixed-route coverage changed")
    for samples in groups.values():
        require(samples.keys() == set(range(1, 10)), "incomplete fixed-route samples")
    return {key: [median(col) for col in zip(*samples.values(), strict=True)]
            for key, samples in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["run", "gate", "down", "width", "tier", "unique", "mapped",
                     "groups_us", "gu_us", "swiglu_us", "down_us", "total_us"])
    for path in args.logs:
        with path.open(encoding="utf8") as stream:
            grouped = read_samples(stream)
        for key, times in sorted(grouped.items()):
            writer.writerow([path.parent.name, *key, *(f"{us:.2f}" for us in times)])


if __name__ == "__main__":
    main()
