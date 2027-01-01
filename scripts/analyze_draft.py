"""Compare speculative decode costs from Spud worker logs, without loading a model."""
import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


def positive(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {name}")
    return value


@dataclass(frozen=True)
class Observation:
    tokens: int  # decode intervals, excluding the first token
    seconds: float
    prefix: tuple[int, ...]
    proposed: int
    passes: int
    rows: int
    draft_s: float
    verify_s: float
    mapped_bytes: int

    def __post_init__(self):
        for key in ("tokens", "passes", "rows"):
            positive(getattr(self, key), key)
        for key in ("proposed", "mapped_bytes"):
            positive(getattr(self, key), key, 0)
        for count in self.prefix:
            positive(count, "prefix bin", 0)
        if not 0 < sum(self.prefix) <= self.passes <= self.rows:
            raise ValueError("inconsistent rounds, passes or rows")
        if sum(i * n for i, n in enumerate(self.prefix)) > self.proposed:
            raise ValueError("accepted more than proposed")
        if self.seconds <= 0 or not all(
            math.isfinite(v) and v >= 0 for v in (self.seconds, self.draft_s, self.verify_s)
        ):
            raise ValueError("invalid timing")


def observation(m):
    """Translate current log formats. Avoid inferring committed tokens from proposal hits."""
    if m.get("stop_rollback") or m["generated"] < 2:
        return None
    if m.get("dflash2"):
        draft = m["dflash2"]
        prefix = tuple(draft["accepted_prefix"])
        if sum(prefix) != draft["rounds"]:
            raise ValueError("incorrect prefix histogram")
        passes = draft["verify_passes"]
    elif m.get("mtp"):
        draft = m["mtp"]
        prefix = tuple(draft["accepted"])
        passes = sum(prefix)  # MTP currently runs one target pass per round
    else:
        return None
    tokens = m["generated"] - 1
    rate = m["decode_tps"]
    if not rate or rate <= 0:
        raise ValueError("missing decode timing")
    return Observation(tokens, tokens / rate, prefix, draft["proposed"], passes,
                       draft["verified_rows"], draft["draft_s"], draft["verify_s"],
                       m["mapped_bytes"])


def summarize(samples):
    """Pool by actual work, independent of draft block length and target width."""
    if not samples:
        raise ValueError("no speculative decode measurements")
    tokens = sum(x.tokens for x in samples)
    seconds = sum(x.seconds for x in samples)
    passes = sum(x.passes for x in samples)
    proposals = sum(x.proposed for x in samples)
    bins = [0] * max(len(x.prefix) for x in samples)
    for x in samples:
        for i, count in enumerate(x.prefix):
            bins[i] += count
    accepted = sum(i * n for i, n in enumerate(bins))
    rounds = sum(bins)
    draft_ms = sum(x.draft_s for x in samples) * 1000
    return dict(
        requests=len(samples), tokens=tokens, decode_tps=tokens / seconds,
        rounds=rounds, accepted_prefix=bins, proposed=proposals,
        accepted_fraction=accepted / proposals if proposals else None,
        proposals_per_round=proposals / rounds, draft_ms_per_round=draft_ms / rounds,
        tokens_per_round=tokens / rounds, target_passes=passes,
        tokens_per_pass=tokens / passes,
        rows_per_token=sum(x.rows for x in samples) / tokens,
        draft_ms_per_token=draft_ms / tokens,
        verify_ms_per_token=sum(x.verify_s for x in samples) * 1000 / tokens,
        mapped_mb_per_token=sum(x.mapped_bytes for x in samples) / 1e6 / tokens,
    )


def analyze(path):
    groups = defaultdict(list)
    skipped = 0
    with path.open(encoding="utf-8-sig") as log:
        for line_number, line in enumerate(log, 1):
            if not line.startswith("Metrics "):
                continue
            try:
                m = json.loads(line[8:])
                sample = observation(m)
                if sample is None:
                    skipped += 1
                else:
                    groups[m["speculation"]].append(sample)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not groups:
        raise ValueError(f"{path}: no usable speculative decode measurements")
    return dict(skipped=skipped, modes={k: summarize(v) for k, v in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(p): analyze(p) for p in args.logs}, indent=2, allow_nan=False))
