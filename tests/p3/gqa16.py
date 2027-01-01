"""CPU-only sparse GQA16 oracle. No model weights, rotary transform or GPU code."""
import argparse
import json
import math
from pathlib import Path


Q_HEADS, KV_HEADS, WIDTH, WINDOW = 32, 2, 128, 2048
LANES = (0, 63, 127)
# Include both sequence lengths and zero-based positions around each wrap.
PROBES = (0, 1, 2046, 2047, 2048, 2049, 4094, 4095, 4096, 4097)


def kv(position, head):
    # Seven distinct keys per KV head. Values distinguish absolute positions
    # even when the key repeats or the physical ring slot is reused.
    p = position
    key = ((p + 3 * head) % 7 - 3, (5 * p + head) % 7 - 3, (3 * p + head) % 7 - 3)
    value = (p / 4096, (2 * head - 1) * (1 + p % 13) / 16, (11 * p + head) % 31 - 15)
    return key, value


def queries(position):
    return tuple((h % 16 - 8, (position + h) % 7 - 3, (5 * h + position) % 11 - 5)
                 for h in range(Q_HEADS))


def attend(rows, query, tile=16):
    """Compute stable softmax in binary64 over the supplied visible KV rows."""
    if tile not in (8, 16) or len(query) != Q_HEADS or not rows:
        raise ValueError("Expected 32 queries, visible KV rows and 8- or 16-head groups")
    result = []
    for head in range(KV_HEADS):
        # Equal keys have equal probabilities. Group them to keep the full
        # 32-head test inexpensive. All three value sums are exactly dyadic.
        sums = {}
        for row in rows:
            key, (a, b, c) = row[head]
            entry = sums.setdefault(key, [0, 0., 0., 0.])
            entry[0] += 1
            entry[1] += a
            entry[2] += b
            entry[3] += c
        first = head * (Q_HEADS // KV_HEADS)
        for start in range(first, first + Q_HEADS // KV_HEADS, tile):
            for u, v, w in query[start:start + tile]:
                scores = [(u * x + v * y + w * z) / math.sqrt(WIDTH) for x, y, z in sums]
                peak = max(scores)
                weights = [math.exp(s - peak) for s in scores]
                totals = [math.fsum(p * t for p, t in zip(weights, column))
                          for column in zip(*sums.values())]
                result.append(tuple(t / totals[0] for t in totals[1:]))
    return tuple(result)


def fixture():
    rows = tuple(tuple(kv(p, h) for h in range(KV_HEADS)) for p in range(PROBES[-1] + 1))
    probes = []
    for p in PROBES:
        q = queries(p)
        prefix = rows[:p + 1]
        probes.append(dict(position=p, query=q, global_output=attend(prefix, q),
                           local_output=attend(prefix[-WINDOW:], q)))
    return dict(schema=1, q_heads=Q_HEADS, kv_heads=KV_HEADS, width=WIDTH,
                window=WINDOW, lanes=LANES, kv=rows, probes=probes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    path = parser.parse_args().out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixture(), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
