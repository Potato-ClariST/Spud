"""CPU checks for the exact repacked IQ3_XXS/Q8_1 operator."""

from pathlib import Path
import re

import numpy as np


def check_tables():
    path = Path("third_party/llama.cpp/ggml/src/ggml-common.h")
    text = path.read_text(encoding="utf8")
    def numbers(tag, n):
        values = text.split(f", {tag}, {n})", 1)[1].split("GGML_TABLE_END", 1)[0]
        nums = [int(x, 0) for x in re.findall(r"0x[0-9a-fA-F]+|\d+", values)]
        if len(nums) != n:
            raise ValueError(f"invalid {tag}")
        return np.asarray(nums, dtype="<u4")
    grid = numbers("iq3xxs_grid", 256)
    rows = grid.view("u1").reshape(-1, 4)
    signs = numbers("ksigns_iq2xs", 128)
    if rows.min() == 0 or rows.max() > 127 or signs.tolist() != [
            i + ((i.bit_count() & 1) << 7) for i in range(128)]:
        raise ValueError("codebook or parity changed")
    vectors = np.column_stack((grid, np.uint32(0x01010100) - grid)).view("i1")
    for s in signs:
        for part in (s, s >> 4):
            selector = (int(part & 15) * 0x00810204 & 0x04040404) | 0x03020100
            got = vectors[:, list(selector.to_bytes(4, "little"))]
            expected = rows.astype("<i2") * np.where((part >> np.arange(4)) & 1, -1, 1)
            if not np.array_equal(got, expected):
                raise ValueError("sign expansion mismatch")
    return rows, signs


def partial(raw, packed, tables):
    """Decode only the sampled raw rows. Use FP64 to emulate single-round FMA."""
    grid, signs = tables
    x = packed.reshape(-1, 36)
    q = x[:, 4:].view("i1").astype("<i4")
    dx = x[:, :2].copy().view("<f2").astype("<f4").ravel()
    w = raw.reshape(len(raw), -1, 98)
    codes = w[:, :, 2:66].reshape(len(w), -1, 8)
    d = w[:, :, :2].copy().view("<f2").astype("<f4").reshape(len(w), -1)
    info = w[:, :, 66:].copy().view("<u4").reshape(len(w), -1)
    mag = grid[codes].reshape(len(w), -1, 4, 8).astype("<i4")
    mask = signs[((info[..., None] >> (np.arange(4)*7)) & 127)]
    signed = mag * np.where((mask[..., None] >> np.arange(8)) & 1, -1, 1)
    dot = (signed.reshape(len(w), -1, 32) * q).sum(axis=2, dtype="<i4")
    ls = (info >> 28).astype("<i4")
    scaled = np.trunc((ls * dot + np.trunc(dot / 2)) / 2)
    result = np.zeros((len(w), 32), dtype="<f4")
    scales = np.repeat(d, 8, axis=1) * dx
    for i in range(0, len(dx), 32):
        v = result[:, :min(32, len(dx)-i)]
        v[:] = v + scaled[:, i:i+32] * scales[:, i:i+32]
    for step in (16, 8, 4, 2, 1):
        result[:, :step] += result[:, step:2*step]
    return result[:, 0]


def oracle(raw, packed, tables, indices):
    sums = [partial(w[indices], packed, tables) for w in raw]
    if len(sums) == 1:
        return sums[0]
    a, b = sums
    with np.errstate(over="ignore"):
        sig = np.float32(1) / (np.float32(1) + np.exp(-a.astype("<f8")).astype("<f4"))
    return (a * sig) * b
