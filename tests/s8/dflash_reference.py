"""Recompute one synthetic Qwen4 DFlash2 proposal on CPU with NumPy.

Inputs are a SPUD_DFLASH_DUMP directory and the pinned BF16 checkpoint.
The reference starts from the target's captured features. It checks the shared
embeddings and independently scores the Q6_K head when --model is supplied.
It never needs HIP or a second inference runtime.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

WEIGHTS_SHA256 = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
WIDTH, WINDOW, VOCAB, MASK = 2048, 2048, 248320, 248077


def checkpoint(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
        if digest.hexdigest() != WEIGHTS_SHA256:
            raise ValueError("unexpected DFlash2 checkpoint")
        f.seek(0)
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    raw = np.memmap(path, mode="r", dtype="<u2", offset=8 + size)
    tensors = {}
    for name, info in header.items():
        if name != "__metadata__":
            start, stop = info["data_offsets"]
            tensors[name] = raw[start // 2:stop // 2].reshape(info["shape"])

    def weights(name, rows=slice(None)):
        # Expand only the requested BF16 rows to keep both codebooks mapped.
        return (tensors[name][rows].astype("<u4") << 16).view("<f4")

    return weights


def tensor(f, name):
    magic, major, _, _, offset, size, digest = struct.unpack("<8sHHIQQ32s", f.read(64))
    if magic != b"SPUDPACK" or major != 2 or size > 64 << 20:
        raise ValueError("expected a Spud v2 pack")
    f.seek(offset)
    manifest = f.read(size)
    if hashlib.sha256(manifest).digest() != digest:
        raise ValueError("manifest checksum")
    table, = [m for m in json.loads(manifest)["tensors"] if m["name"] == name]
    return table


def q6_blocks(raw):
    """Unpack Q6_K low nibbles, high bit pairs and signed 16-value scales."""
    blocks = np.ascontiguousarray(raw).reshape(-1, 210)
    low = blocks[:, :128].reshape(-1, 2, 2, 32)
    high = blocks[:, 128:192].reshape(-1, 2, 1, 32)
    codes = np.concatenate([low & 15, low >> 4], axis=2)
    shifts = np.arange(0, 8, 2, dtype=np.uint8)[None, None, :, None]
    codes |= ((high >> shifts) & 3) << 4
    factors = blocks[:, 192:208].view(np.int8).astype(np.float32)
    factors *= blocks[:, 208:].view("<f2").astype(np.float32)
    return ((codes.reshape(-1, 16, 16).astype(np.float32) - 32) * factors[..., None]).reshape(-1, 256)


def head_logits(pack, hidden):
    """Score the complete draft head with independent, bounded-size CPU tiles."""
    with pack.open("rb") as f:
        table = tensor(f, "output.weight")
        if (table["encoding"], table["layout"], table["dims"]) != ("Q6_K", "block_le", [WIDTH, VOCAB]):
            raise ValueError("expected block_le Q6_K vocabulary head")
        f.seek(table["offset"])
        # Match the Q6_K MMQ operand, one activation scale per 256 values.
        x = hidden.reshape(-1, WIDTH // 256, 256)
        peak = np.max(np.abs(x), axis=-1, keepdims=True)
        inv = np.divide(127., peak, out=np.ones_like(peak), where=peak != 0)
        quantized = (np.rint(x * inv) / inv).reshape(len(hidden), WIDTH)
        result = np.empty((len(hidden), VOCAB), np.float32)
        for start in range(0, VOCAB, 2048):
            n = min(2048, VOCAB - start)
            data = np.fromfile(f, dtype=np.uint8, count=n * (WIDTH // 256) * 210)
            w = q6_blocks(data).reshape(n, WIDTH)
            result[:, start:start+n] = quantized @ w.T
        return result


def embeddings(pack, anchor):
    """Decode two Q5_K or IQ4_NL rows independently from the block_le target pack."""
    with pack.open("rb") as f:
        table = tensor(f, "token_embd.weight")
        if (table["encoding"] not in ("Q5_K", "IQ4_NL") or table["layout"] != "block_le"
                or table["dims"] != [WIDTH, VOCAB]):
            raise ValueError("expected block_le Q5_K or IQ4_NL embeddings")

        def decode(token):
            if table["encoding"] == "IQ4_NL":
                count = WIDTH // 32
                f.seek(table["offset"] + token * count * 18)
                blocks = np.fromfile(f, dtype=np.uint8, count=count * 18).reshape(count, 18)
                scale = blocks[:, :2].view("<f2").astype(np.float32)
                codes = np.hstack((blocks[:, 2:] & 15, blocks[:, 2:] >> 4))
                levels = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                                   1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
                return (scale * levels[codes]).ravel()
            f.seek(table["offset"] + token * 8 * 176)
            blocks = np.fromfile(f, dtype=np.uint8, count=8 * 176).reshape(8, 176)
            d, m = blocks[:, :4].view("<f2").astype(np.float32).T
            low, high, shared = np.split(blocks[:, 4:16], 3, axis=1)
            scales = np.hstack((low & 63, (shared & 15) | ((low >> 6) << 4)))
            minima = np.hstack((high & 63, (shared >> 4) | ((high >> 6) << 4)))
            nibble = blocks[:, 48:].reshape(8, 4, 32)
            q = np.stack((nibble & 15, nibble >> 4), axis=2).reshape(8, 8, 32)
            for i in range(8):
                q[:, i] |= ((blocks[:, 16:48] >> i) & 1) << 4
            return ((d[:, None] * scales)[:, :, None] * q - (m[:, None] * minima)[:, :, None]).ravel()

        return np.vstack([decode(anchor)] + [decode(MASK)] * 7)


def rms(x, gain):
    return x * gain / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def rotated(x, gain, start):
    """Headwise RMS and full NeoX rotation using absolute positions."""
    x = rms(x.reshape(len(x), -1, 128), gain)
    a, b = np.split(x, 2, axis=-1)
    omega = (1e7 ** (-np.arange(64) / 64)).astype(np.float32)
    angle = np.arange(start, start + len(x), dtype=np.float32)[:, None, None] * omega
    c, s = np.cos(angle), np.sin(angle)
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def conv(x, coeff):
    # No history crosses the left boundary of a draft block.
    out = x * coeff[:, 0]
    out[1:] += x[:-1] * coeff[1:, 1]
    return out


def attention(q, k, v):
    # Match each group of eight query heads to its key/value head. The
    # final len(q) keys belong to the local query block, including masks.
    rows = len(q)
    scores = np.einsum("bghd,tgd->bght", q.reshape(rows, 2, 8, 128), k) / np.float32(128 ** .5)
    for i in range(rows):
        end = len(k) - rows + i + 1
        scores[i, :, :, :max(end - WINDOW, 0)] = -np.inf
        scores[i, :, :, end:] = -np.inf
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    prob /= prob.sum(axis=-1, keepdims=True)
    return np.einsum("bght,tgd->bghd", prob, v).reshape(rows, WIDTH)


def forward(w, taps, x, pos):
    first = pos - len(taps)
    context = rms(taps @ w("fc.weight").T, w("hidden_norm.weight"))
    cache = []
    for layer in range(5):
        def weight(name, layer=layer):
            return w(f"layers.{layer}.{name}")

        def kv(source, start):
            k = rotated(source @ weight("self_attn.k_proj.weight").T, weight("self_attn.k_norm.weight"), start)
            v = (source @ weight("self_attn.v_proj.weight").T).reshape(len(source), 2, 128)
            return k, v

        k, v = kv(context, first)
        cache.append(np.hstack([k.reshape(len(k), 256), v.reshape(len(v), 256)]))
        for stage, norm in (("attention", "input"), ("mlp", "post_attention")):
            y = rms(x, weight(norm + "_layernorm.weight"))
            dynamic = y @ weight(stage + "_conv.kernel_projection.weight").T
            coeff = weight(stage + "_conv.base_kernel") + dynamic.reshape(8, 2, 2, 128).repeat(16, axis=-1)
            y = conv(y, coeff[:, 0])
            if stage == "attention":
                q = rotated(y @ weight("self_attn.q_proj.weight").T, weight("self_attn.q_norm.weight"), pos)
                local_k, local_v = kv(y, pos)
                y = attention(q, np.vstack((k, local_k)), np.vstack((v, local_v)))
                y = y @ weight("self_attn.o_proj.weight").T
            else:
                gate = y @ weight("mlp.gate_proj.weight").T
                up = y @ weight("mlp.up_proj.weight").T
                y = (gate * np.exp(-np.logaddexp(0, -gate)) * up) @ weight("mlp.down_proj.weight").T
            x = x + conv(y, coeff[:, 1])
    hidden = rms(x, w("norm.weight"))
    return np.stack(cache), hidden, hidden[1:] @ w("candidate_selector.hidden_projection.weight").T


def select(w, logits, features, prev):
    result = []
    for scores, feature in zip(logits, features, strict=True):
        # The row log-softmax offset is shared by all 16 candidates.
        candidates = np.argsort(-scores, kind="stable")[:16]
        pred = w("candidate_selector.predecessor_codebook", prev)
        succ = w("candidate_selector.successor_codebook", candidates)
        prev = int(candidates[np.argmax(scores[candidates] + succ @ (feature * pred))])
        result.append(prev)
    return result


def compare(name, expected, actual, tolerance=2e-3):
    """Require bounded relative L2 in every row so a single stale slot cannot hide."""
    if expected.shape != actual.shape or not np.isfinite(actual).all():
        raise ValueError(f"{name}: invalid shape or nonfinite result")
    diff = np.linalg.norm(expected - actual, axis=-1)
    error = float((diff / np.maximum(np.linalg.norm(expected, axis=-1), 1e-12)).max())
    if not error <= tolerance:
        raise ValueError(f"{name}: max row relative L2 {error} exceeds {tolerance}")
    return error


def check(weights, dump, model=None):
    def read(name, shape, dtype="<f4"):
        path = dump / name
        if path.stat().st_size != np.prod(shape) * 4:
            raise ValueError(f"{name}: wrong byte count")
        return np.fromfile(path, dtype=dtype).reshape(shape)

    metadata = json.loads((dump / "metadata.json").read_text(encoding="utf8"))
    pos, anchor = metadata["pos"], metadata["anchor"]
    if not (1 <= pos < 262144 and 0 <= anchor < VOCAB):
        raise ValueError("invalid position or anchor")
    n = min(pos, WINDOW)
    taps = read("taps.f32", (n, 5 * WIDTH))
    x = read("embeddings.f32", (8, WIDTH))
    if not np.array_equal(x[1:], np.broadcast_to(x[1], x[1:].shape)) or not x[1].any():
        raise ValueError("expected seven identical nonzero mask embeddings")
    errors = {}
    if model is not None:
        errors["embedding"] = compare("embedding", embeddings(model, anchor), x, 1e-6)
    w = checkpoint(weights)
    cache, hidden, features = forward(w, taps, x, pos)
    ring = read("cache.f32", (5, WINDOW, 512))[:, np.arange(pos - n, pos) % WINDOW]
    for name, channels in (("key", slice(0, 256)), ("value", slice(256, 512))):
        errors[name] = compare(name, cache[:, :, channels], ring[:, :, channels])
    errors["hidden"] = compare("hidden", hidden, read("hidden.f32", (8, WIDTH)))
    errors["selector"] = compare("selector", features, read("selector.f32", (7, 256)))
    logits = read("logits.f32", (7, VOCAB))
    if not np.isfinite(logits).all():
        raise ValueError("invalid shared logits")
    if model is not None:
        # Isolate projection error from accumulation error in the preceding graph.
        independent = head_logits(model, read("hidden.f32", (8, WIDTH))[1:])
        errors["head"] = compare("head", independent, logits)
        if select(w, independent, features, anchor) != select(w, logits, features, anchor):
            raise ValueError("independent head changed a draft token")
    expected = select(w, logits, features, anchor)
    actual = read("ids.u32", (7,), "<u4").tolist()
    if actual != expected:
        raise ValueError(f"selector mismatch: CPU {expected}, GPU {actual}")
    return {"position": pos, "active_rows": n, "max_row_relative_l2": errors, "ids": actual}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="independently check target embeddings and Q6_K logits")
    args = parser.parse_args()
    print(json.dumps(check(args.weights, args.dump, args.model), indent=2))
