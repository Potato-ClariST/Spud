"""CPU-only structural check of Q5_K striped unpacking, LDS views and token tails.

Compare integer codes and the scale/minimum bytes before the original
p16 FP16 conversion. The GPU benchmark independently checks output bits.
"""
import random
import struct


def original(b, col):
    group, k = divmod(col, 32)
    if group < 4:
        a, m = b[4 + group] & 63, b[8 + group] & 63
    else:
        z = b[8 + group]
        a = (z & 15) | ((b[group] >> 6) << 4)
        m = (z >> 4) | ((b[group + 4] >> 6) << 4)
    low = b[48 + 32 * (group // 2) + k] >> (4 * (group % 2))
    high = (b[16 + k] >> group) & 1
    return (low & 15) | (high << 4), a, m


def striped(b, part):
    half, side = divmod(part, 2)
    u0, u1, u2 = struct.unpack_from("<III", b, 4)
    a0, m0 = u0 & 0x3F3F3F3F, u1 & 0x3F3F3F3F
    a1 = (u2 & 0x0F0F0F0F) | ((u0 >> 2) & 0x30303030)
    m1 = ((u2 >> 4) & 0x0F0F0F0F) | ((u1 >> 2) & 0x30303030)
    sel = 0x03020100 | (0x04040404 * half)
    a, m = struct.pack("<II", a0, a1), struct.pack("<II", m0, m1)
    qh = struct.unpack_from("<4I", b, 16 + 16 * side)
    for g in range(4):
        qs = struct.unpack_from("<4I", b, 48 + 64 * half + 32 * (g // 2) + 16 * side)
        i = (sel >> (g * 8)) & 255
        for j, (top, low) in enumerate(zip(qh, qs)):
            v = (low >> (4 * (g % 2))) & 0x0F0F0F0F
            v |= (((top >> (4 * half)) >> g) & 0x01010101) << 4
            for k in range(4):
                yield half, 2 * g + side, 4 * j + k, ((v >> (8 * k)) & 255, a[i], m[i])


def panel(blocks):
    tile = {}
    for tid in range(256):
        row, part = divmod(tid, 4)
        for half, k, slot, v in striped(blocks[row], part):
            i, byte = divmod(slot, 8)
            addr = half, k, row ^ (2 * half), i ^ (part % 2) ^ ((row >> 2) & 1), byte
            assert addr not in tile
            tile[addr] = v
    assert len(tile) == 64 * 256
    for row, b in enumerate(blocks):
        for col in range(256):
            half, rem = divmod(col, 128)
            k, rem = divmod(rem, 16)
            hi, byte = divmod(rem, 8)
            addr = half, k, row ^ (2 * half), hi ^ (k % 2) ^ (((row % 16) >> 2) & 1), byte
            assert tile[addr] == original(b, col), (row, col, addr)
    return len(tile)


def check_lap():
    counts = list(range(1, 130)) + [473, 511, 512, 513, 1308, 1435, 1544, 1606, 2060, 4096, 4462, 8192]
    for count in counts:
        owned = []
        for wave in range(8 * ((count + 511) // 512)):
            own = 64 * wave
            if own >= count:
                continue
            start = min(own, count - 64) if count >= 64 else 0
            for t in range(4):
                for c in range(16):
                    index = start + 16 * t + c if count >= 64 else min(16 * t + c, count - 1)
                    assert 0 <= index < count
                for hi in range(2):
                    for e in range(8):
                        i = t * 16 + hi * 8 + e
                        if (i < own - start if count >= 64 else i >= count):
                            continue
                        assert own <= start + i < min(own + 64, count)
                        owned.append(start + i)
        assert owned == list(range(count))
    print(f"{len(counts)} token lengths, contiguous in-bounds reads and single-writer token coverage")


def check_tiles():
    cases = 0
    # Row and token grids form a Cartesian product. Validate both axes
    # separately, including a nonzero first row and sub-tile dimensions.
    for r, t in [(4, 4), (4, 2), (2, 4), (2, 2)]:
        rows_per_group, waves = 16 * r, 2 * r
        assert 32 * waves == 4 * rows_per_group
        for rows, first in [(1, 0), (31, 29), (33, 0), (64, 1), (130, 64), (2048, 0), (12288, 0)]:
            out = []
            for row0 in range(first, rows, rows_per_group):
                for part in range(r):
                    for c in range(16):
                        row = row0 + 16 * part + c
                        if row < rows:
                            out.append(row)
            assert out == list(range(first, rows))
            cases += 1
        for count in [1, 15, 16, 31, 32, 63, 64, 127, 128, 129, 255, 256, 473, 512, 513, 8191, 8192]:
            out = []
            for group in range(0, count, waves * 16 * t):
                for wave in range(waves):
                    tok0 = group + wave * 16 * t
                    if tok0 >= count:
                        continue
                    for part in range(t):
                        for h in range(2):
                            for e in range(8):
                                tok = tok0 + part * 16 + h * 8 + e
                                if tok < count:
                                    out.append(tok)
            assert out == list(range(count))
            cases += 1
    print(f"{cases} independent row or token coverage cases across all tile sizes")


def run():
    check_lap()
    check_tiles()
    rng = random.Random(9070)
    cases = [bytes([v]) * 176 for v in [0, 255, 0x55, 0xAA]]
    cases += [bytes([1 << i]) * 176 for i in range(8)]
    cases += [rng.randbytes(176) for _ in range(64 * 16 - len(cases))]
    checked = sum(panel(cases[i:i + 64]) for i in range(0, len(cases), 64))
    print(f"{checked} Q5_K code/scale/minimum tuples, unique LDS stores, exact WMMA reads")


if __name__ == "__main__":
    run()
