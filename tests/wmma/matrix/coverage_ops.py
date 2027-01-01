"""Export measured operator checks. These are not model quality thresholds."""
from pathlib import Path
import re
import sys
from stats import save


def extract(text, count):
    if "test result: ok." not in text:
        raise ValueError("incomplete GPU suite")
    rows = re.findall(r"^(\w+) dense=(\S+) decode=(\S+) prompt=(\S+)$", text, re.M)
    if len(rows) != count or len({x[0] for x in rows}) != count:
        raise ValueError("missing or duplicate universal format")
    for enc, dense, decode, prompt in rows:
        tiers = dict(re.findall(rf"^{enc} rows=(\d+) relative=(\S+)$", text, re.M))
        half = re.findall(rf"^{enc} relative=(\S+) worst=(\S+)$", text, re.M)
        expert = re.findall(
            rf"^Nano \[{enc}, (\w+)\] (\d+x\d+) rows=(\d+) half=(\w+) max L2=(\S+)$",
            text, re.M)
        if not expert or len(half) != 1 or not {"1", "9"} <= tiers.keys():
            raise ValueError(f"{enc} incomplete")
        down, shape = expert[0][:2]
        expert = [(d,r,h,v) for d,s,r,h,v in expert if s == shape]
        recorded = re.findall(rf"^Nano recorded \[{enc}, {down}\] rows=(\d+)$", text, re.M)
        def widths(ns):
            return "/".join(str(i) for i in sorted(set(map(int, ns))))
        cases = widths(r for d,r,h,v in expert if d == down and h == "false")
        if widths(recorded) != "2/5" or cases != "1/2/5/259":
            raise ValueError(f"{enc} {cases} {recorded}")
        def worst(value):
            return max((float(v) for d,r,h,v in expert if h == value and d == down), default="N/A")
        yield dict(encoding=enc, dense_t1=tiers["1"], dense_t9=tiers["9"],
                   dense_half_relative=half[0][0], dense_half_worst=half[0][1],
                   qwen_dense=dense, qwen_decode=decode, qwen_prompt=prompt,
                   nano_down=down, nano_shape=shape, nano_q8_rows=cases, nano_recorded_rows=widths(recorded),
                   nano_q8_max_l2=worst("false"), nano_half_max_l2=worst("true"))


if __name__ == "__main__":
    log, out, count = sys.argv[1:]
    save(Path(out), list(extract(Path(log).read_text(), int(count))))
