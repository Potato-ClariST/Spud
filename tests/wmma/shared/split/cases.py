"""Synthetic Q8 lists with the exact partitioning in ops/sparse.rs."""
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"gqa"))
import ops_bench as ops

EMPTY = 0xffffffff
FAULTS = ("poison", "overflow", "masked_overflow")


@dataclass(frozen=True)
class Case:
    start: int
    rows: int
    offset: int = 0
    listed: int = 2048
    kv: int = 1
    verify: bool = False
    probe: str = ""
    stage: str = "partial"
    d = 256
    policy = "list256"
    window = dense = 0

    def __post_init__(self):
        if not (1 <= self.rows <= 64 and 1 <= self.listed <= 2048 and self.kv in (1, 2)
                and self.start >= 0 and self.offset >= 0 and self.offset+self.rows <= 8192
                and self.start+self.offset+self.rows <= 262144):
            raise ValueError("unsupported shape")

    @property
    def name(self):
        return (f"{self.stage}-{self.probe or 'time'}-p{self.start}-o{self.offset}-t{self.rows}"
                f"-k{self.listed}-h{self.kv}-s{self.splits}")

    @property
    def first(self):
        return self.start

    @property
    def splits(self):
        full = self.verify and self.rows <= 5
        return min((self.listed+15)//16, 128 if full else max(1,128//self.rows))

    @property
    def grid(self):
        return self.kv*self.splits, self.rows

    @property
    def heads(self):
        return 16*self.kv

    @property
    def merged(self):
        return self.stage == "merged"

    def assigned(self, part):
        # Independently enumerate the control loop's strided groups.
        return [i for begin in range(part*16, self.listed, self.splits*16)
                for i in range(begin, min(self.listed, begin+16))]


def cases():
    checks = [
        # The first slices have fewer visible positions than top_k. Whole
        # partitions can be empty even when a query has at least one key.
        Case(0, 64, probe="mask"),
        Case(0, 63, offset=64, probe="mask"),
        Case(0, 42, offset=1984, probe="mask"),
        Case(8192, 17, offset=8128, listed=2023, probe="mask"),
        Case(2048, 7, offset=128, kv=2, probe="mask"),
        Case(4096, 4, verify=True, probe="mask"),
        Case(4096, 5, probe="mask"),
        Case(4096, 1, probe="mask"),
        Case(253952, 64, offset=8128, probe="boundary"),
        Case(2048, 17, listed=145, probe="boundary"),
        *(Case(2048, 17, listed=256, probe=name) for name in FAULTS),
    ]
    # Primary shapes are 64-row prompt slices. Short tails are separate.
    timed = [
        Case(0, 64, offset=8128), Case(8192, 64), Case(65536, 64, offset=8128),
        Case(65536, 32, offset=128), Case(8192, 17, offset=64),
    ]
    return [[replace(case, stage=stage) for case in points for stage in ("partial", "merged")]
            for points in (checks, timed)]


def inputs(case, seed):
    # Generate the logical history once. Move the prefix of this tile to
    # pending, without renumbering IDs or moving the actual 'first' boundary.
    q, history, recent, ids = ops.inputs(replace(case, start=case.start+case.offset, offset=0), seed)
    live = history[:max(1, case.start)].copy()
    pending = np.concatenate((history[case.start:case.start+case.offset], recent))
    if case.probe in FAULTS:
        q.fill(0.)
        ids[:] = np.arange(case.listed)
        if case.probe != "poison":
            v = live[0, 1, 0, 0]
            v[:2].view("<f2")[0] = 1024.
            v[2:] = 0
            v[2+19] = 127
            if case.probe == "masked_overflow":
                # Same V pointer as the original masked padding operand.
                ids[:, 0] = EMPTY
    elif case.probe != "mask":
        # Page selection emits retained token indices in original order.
        ids.sort(axis=1)
        if case.offset:
            ids[:, -1] = case.start+case.offset+np.arange(case.rows)
    for i, row in enumerate(ids):
        valid = row[row != EMPTY]
        if not len(valid) or valid.max() > case.start+case.offset+i:
            raise ValueError("invalid test IDs")
    if case.offset and not np.any((ids != EMPTY) & (ids >= case.start+case.rows)):
        raise ValueError("later slice did not address the outer pending buffer")
    return q, live, pending, ids


def oracle(case, y, ids):
    """Independent per-part mass, peak and sum checks; no candidate tolerances."""
    p = None if case.merged else y.reshape(case.rows, case.heads, case.splits, case.d+2)
    if case.probe in FAULTS:
        width = 32 if case.probe == "poison" else 1
        first = 0 if width == 32 else 19
        values = y if case.merged else p[:, :, 0, 2:]
        if p is not None and (not np.isfinite(p[..., :2]).all() or not np.isfinite(p[:, :, 1:]).all()):
            raise ValueError("invalid values spread to other partitions or softmax")
        bad = values[:, :, first:first+width]
        kind = np.isposinf if case.probe == "overflow" else np.isnan
        if not kind(bad).all() or np.count_nonzero(~np.isfinite(values)) != bad.size:
            raise ValueError("V poison or isolated overflow propagated incorrectly")
        return
    if not np.isfinite(y).all():
        raise ValueError("unexpected nonfinite")
    if case.probe != "mask":
        if p is not None and not (p[..., 1] > 0).all():
            raise ValueError("empty unexpected partition")
        return
    for part in range(1 if case.merged else case.splits):
        assigned = ids if case.merged else ids[:, case.assigned(part)]
        valid = assigned != EMPTY
        counts = valid.sum(axis=1)
        sums = np.where(valid, assigned%7+1, 0).sum(axis=1)/128
        if case.merged:
            expected = (sums/counts).astype("<f4")
            if not (np.abs(y-expected[:, None, None]) <= np.spacing(expected)[:, None, None]).all():
                raise ValueError("merged mask average exceeds one ULP")
        else:
            rows = p[:, :, part]
            peak = np.where(counts > 0, np.float32(0), np.float32(-3.e38))
            if not ((rows[..., 0] == peak[:, None]).all()
                    and (rows[..., 1] == counts[:, None]).all()
                    and (rows[..., 2:] == sums[:, None, None]).all()):
                raise ValueError(f"partition {part} does not match the visible ID list")
