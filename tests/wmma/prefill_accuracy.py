"""CPU diagnostics for captured, fixed resident routes. No engine, tuning or acceptance."""
import argparse
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

SPECS = {"v35-iq3s": {0: "IQ3_XXS", 10: "IQ3_S", 16: "IQ4_XS"},
         "v35-q4": {0: "Q4_K", 24: "Q5_K"}}


def round_half(x):
    return x.astype("<f2").astype("f8")


@dataclass
class Activations:
    codes: np.ndarray
    scale: np.ndarray
    step: np.ndarray

    def values(self, rounded=True):
        d = self.scale if rounded else self.step.astype("f8")
        return (self.codes*d[..., None]).reshape(len(d), -1)


def quantize(x):
    """Match tile_pack_vec. roundf is ties-away, while half conversion is ties-even."""
    if x.ndim != 2 or x.shape[1] % 32 or not np.isfinite(x).all():
        raise ValueError("expected finite rows of K32 groups")
    groups = x.astype("f4").reshape(len(x), -1, 32)
    step = np.max(abs(groups), axis=-1, keepdims=True)/np.float32(127)
    ratios = np.divide(groups, step, out=np.zeros_like(groups), where=step != 0)
    codes = np.copysign(np.floor(abs(ratios).astype("f8") + .5), ratios).astype("i4")
    if np.max(abs(codes)) > 127:
        raise ValueError("Q8 overflow")
    step = step[..., 0]
    return Activations(codes, round_half(step), step)


@dataclass
class Weights:
    codes: np.ndarray
    scale: np.ndarray
    offset: np.ndarray
    exact: np.ndarray
    native: np.ndarray
    half: np.ndarray


def weights(code, scale, offset, center):
    # FP16 rounds (scale*256) and (offset*256), then rounds the fused result.
    # F64 represents each product and sum of these narrow operands exactly.
    exact = code*scale[..., None]+offset[..., None]
    half = round_half(code*round_half(scale*256)[..., None]+round_half(offset*256)[..., None])/256
    # Q5_K stores its signed codes relative to 16 only in the integer kernel.
    code = code.astype("i4")-center
    offset = (offset+scale*center).astype("f4").astype("f8")
    native = code*scale[..., None]+offset[..., None]
    flat = [v.reshape(len(v), -1) for v in (exact, native, half)]
    return Weights(code, scale, offset, *flat)


def unpack(gguf, raw, tp):
    # Use the reader's codebook constants. Check the independent block decode
    # against the reader, including each group scale, sign and minimum.
    ref = gguf.dequantize(raw, tp)
    fmt = tp.name
    v = raw.reshape(-1, gguf.GGML_QUANT_SIZES[tp][1])
    d = v[:, :2].copy().view("<f2").astype("f8")
    offset = np.zeros((len(v), 8), dtype="f8")
    group = np.arange(8)
    if fmt in ("Q4_K", "Q5_K"):
        a, b, c = np.split(v[:, 4:16], 3, axis=1)
        scale = d*np.hstack((a & 63, (c & 15) | (a >> 6) << 4))
        minimum = np.hstack((b & 63, (c >> 4) | (b >> 6) << 4))
        offset = -v[:, 2:4].copy().view("<f2").astype("f8")*minimum
        lo = v[:, -128:].reshape(-1, 4, 32)[:, group//2]
        code = (lo >> ((group % 2)*4)[:, None]) & 15
        if fmt == "Q5_K":
            code |= ((v[:, None, 16:48] >> group[:, None]) & 1) << 4
    elif fmt == "IQ4_XS":
        low = (v[:, 4+group//2] >> ((group % 2)*4)) & 15
        high = (v[:, 2:4].copy().view("<u2") >> (group*2)) & 3
        scale = d*((low | (high << 4)).astype("i4")-32)
        lo = v[:, 8:].reshape(-1, 8, 16)
        code = np.array(gguf.IQ4_NL.kvalues)[np.concatenate((lo & 15, lo >> 4), axis=2)]
    elif fmt in ("IQ3_XXS", "IQ3_S"):
        grid = getattr(gguf, fmt).grid.reshape(-1, 4).astype("i4")
        index = v[:, 2:66].astype("i4")
        if fmt == "IQ3_S":
            index |= np.unpackbits(v[:, 66:74], axis=1, bitorder="little").astype("i4") << 8
            sign_bits = v[:, 74:106]
            scale = d*(1+2*((v[:, 106+group//2] >> (group % 2*4)) & 15))
        else:
            s = v[:, 66:].copy().view("<u4")
            scale = d*((s >> 28)+.5)*.5
            lookup = np.frombuffer(gguf.IQ2_XXS.ksigns, dtype="u1")
            sign_bits = lookup[(s[..., None] >> (np.arange(4)*7)) & 127]
        negative = np.unpackbits(sign_bits.reshape(len(v), -1), axis=1, bitorder="little")
        code = grid[index].reshape(-1, 8, 32)*np.where(negative.reshape(-1, 8, 32), -1, 1)
    else:
        raise ValueError(fmt)
    w = weights(code.reshape(len(raw), -1, 32), scale.reshape(len(raw), -1),
                offset.reshape(len(raw), -1), 16 if fmt == "Q5_K" else 0)
    if not np.array_equal(w.exact.astype("f4"), ref):
        raise ValueError(f"GGUF decoder discrepancy {fmt}")
    return w


def grouped(x, w, stored_sum=False):
    """K32 i32 dots, f32 weight multiply and successive fused adds, modeled on CPU."""
    dots = np.einsum("tgc,rgc->trg", x.codes, w.codes, dtype="i4")
    val = (dots*w.scale).astype("f4").astype("f8")
    z = x.codes.sum(axis=2)
    sums = round_half(z*x.step) if stored_sum else z*x.scale
    accum = np.zeros(dots.shape[:2], dtype="f8")
    affine = np.any(w.offset)
    for j in range(dots.shape[-1]):
        accum = (accum+val[..., j]*x.scale[:, None, j]).astype("f4").astype("f8")
        if affine:
            accum = (accum+w.offset[:, j]*sums[:, None, j]).astype("f4").astype("f8")
    return accum


def swiglu(y):
    # Units of the real down operand. Avoid overflow for very negative gates.
    gate, up = y
    return gate*(up/16)*np.exp(-np.logaddexp(0., -gate))


def metrics(trial, ref):
    a = np.asarray(trial, dtype="f8").ravel()
    b = np.asarray(ref, dtype="f8").ravel()
    if a.size != b.size or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("missing or nonfinite sample")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return dict(count=a.size, changes=int(np.count_nonzero(a != b)),
                max_abs=float(abs(a-b).max()),
                rel_l2=float(np.linalg.norm(a-b)/nb) if nb else "N/A",
                cosine=float(np.clip(a@b/(na*nb), -1, 1)) if na and nb else "N/A")


def select_rows(desc, pairs):
    if not len(desc):
        raise ValueError("no resident experts")
    # Probe both extremes plus the longest descriptor. No padding lanes.
    take = np.unique(np.r_[np.linspace(0, len(desc)-1, 16, dtype=int), np.argmax(desc[:, 2])])
    by_slot = {}
    for slot, start, count in desc[take].astype(int):
        if not 1 <= count <= 64 or start < 0 or start+count > len(pairs):
            raise ValueError("bad extent")
        loc = start+np.linspace(0, count-1, min(count, 8), dtype=int)
        ids = pairs[loc]
        if not np.all((ids & 255) == slot):
            raise ValueError("expert mapping changed")
        by_slot.setdefault(slot, []).extend((ids >> 8).tolist())
    if any(len(v) != len(set(v)) for v in by_slot.values()):
        raise ValueError("duplicate token/expert")
    return by_slot


def analyse(gguf, asset, model, layer, path):
    # Import the capture parser only. This script never instantiates a device.
    from live_prefill import matrices, parse
    x, slabs, inv, header = parse(path)
    desc, pairs, physical = slabs[0]
    fmt, raw, tp = matrices(gguf, asset, layer, inv, header)
    if fmt != SPECS[model][layer] or not np.array_equal(physical, np.arange(len(physical))):
        raise ValueError("unexpected capture type")
    selected = select_rows(desc, pairs)
    rows = np.linspace(0, 511, 64, dtype=int)
    unique = np.unique(np.concatenate(list(selected.values())))
    source = x[unique].astype("f8")
    q = quantize(x[unique])
    meta = dict(model=model, layer=layer, fmt=fmt, tokens=len(x), resident_pairs=len(pairs),
                sampled_pairs=sum(map(len, selected.values())), sampled_experts=len(selected),
                sampled_columns=len(rows), unique_tokens=len(unique), fixed_routing=True,
                capture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                q8_rail_values=int((abs(q.codes) == 127).sum()),
                q8_scale_zeros=int(((q.step != 0) & (q.scale == 0)).sum()))
    def result(stage, probe, ref_name, trial, ref):
        return dict(meta, stage=stage, probe=probe, reference=ref_name, **metrics(trial, ref))

    yield result("x", "fp16", "f32", round_half(source/16)*16, source)
    yield result("x", "q8", "f32", q.values(), source)
    yield result("x", "q8_full_step", "f32", q.values(False), source)
    yield result("x", "q8", "q8_full_step", q.values(), q.values(False))

    values, w_delta, w_ref = {}, {"fp16": [], "int8": []}, []
    for slot, token_ids in selected.items():
        a = x[token_ids].astype("f8")
        a16 = round_half(a/16)*16
        aq = quantize(x[token_ids])
        ws = [unpack(gguf, z[inv[slot], rows], tp) for z in raw]
        for w in ws:
            w_ref.append(w.exact.ravel())
            w_delta["fp16"].append(w.half.ravel())
            w_delta["int8"].append(w.native.ravel())
        def record(name, fn):
            values.setdefault(name, []).append(np.stack([fn(w) for w in ws]))
        record("f64", lambda w: a@w.exact.T)
        record("f32", lambda w: a.astype("f4")@w.exact.T.astype("f4"))
        record("fp16_w", lambda w: a@w.half.T)
        record("fp16_x", lambda w: a16@w.exact.T)
        record("fp16", lambda w: a16@w.half.T)
        record("int8_w", lambda w: a@w.native.T)
        record("q8_x", lambda w: aq.values()@w.exact.T)
        record("q8_full_step", lambda w: aq.values(False)@w.exact.T)
        record("int8", lambda w: aq.values()@w.native.T)
        record("int8_grouped", lambda w: grouped(aq, w))
        if fmt in ("Q4_K", "Q5_K"):
            record("int8_stored_sum", lambda w: grouped(aq, w, True))
    exact = np.concatenate(w_ref)
    for name, vals in w_delta.items():
        yield result("w", name, "gguf", np.concatenate(vals), exact)
    proj = {k: np.concatenate(v, axis=1).astype("f8") for k, v in values.items()}
    post = {k: swiglu(v) for k, v in proj.items()}
    compares = [(k, "f64") for k in proj if k != "f64"]
    compares.extend([("q8_x", "q8_full_step"), ("int8_grouped", "int8"), ("int8_grouped", "fp16")])
    if "int8_stored_sum" in proj:
        compares.append(("int8_stored_sum", "int8_grouped"))
    for name, base in compares:
        yield result("gate_up", name, base, proj[name], proj[base])
        yield result("swiglu", name, base, post[name], post[base])
    ref, trial = proj["f64"], proj["int8_grouped"]
    for i, name in enumerate(("int8_gate_only", "int8_up_only")):
        mixed = ref.copy()
        mixed[i] = trial[i]
        yield result("swiglu", name, "f64", swiglu(mixed), post["f64"])
    for name in ("fp16", "int8_grouped"):
        out = round_half(post[name])
        yield result("down_operand", name+"_store", name, out, post[name])
        yield result("down_operand", name+"_store", "f64", out, post["f64"])
    yield result("down_operand", "int8_grouped_store", "fp16_store",
                 round_half(post["int8_grouped"]), round_half(post["fp16"]))


def main():
    from bench import reader
    from replay import load
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--gguf-py", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--model", choices=SPECS)
    p.add_argument("--tokens", type=int, nargs="+")
    p.add_argument("--lab", default="intpref")
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a fresh CSV")
    assets = load(args.root/"unsloth/assets.json")
    gguf = reader(args.gguf_py)
    results = []
    for model in ([args.model] if args.model else SPECS):
        cap = args.root/args.lab/("capture-"+model.removeprefix("v35-"))/"capture"
        sizes = sorted({int(z.stem.split("-")[1]) for z in cap.glob("prefill-*-0.bin")})
        if not sizes:
            raise FileNotFoundError(cap)
        for t in sorted(set(args.tokens or sizes)):
            for layer in SPECS[model]:
                file = cap/f"prefill-{t}-{layer}.bin"
                sample = list(analyse(gguf, assets[model], model, layer, file))
                results.extend(sample)
                print(model, t, layer, sample[0]["fmt"], sample[0]["sampled_pairs"],
                      "int8 vs fp16 down operand L2", sample[-1]["rel_l2"], flush=True)
    with args.out.open("x", encoding="utf8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
