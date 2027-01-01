"""Generate fixed development windows, or score dense_likelihood dumps, separately from acceptance."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from replay import digest, holdout, save, sha, tokens


def prepare(cli, model, out):
    docs = []
    for i in range(60):
        docs.append(f"第 {i} 號倉有 {17+i} 箱茶，送走 {i} 箱，仲有 17 箱。"
                    f" Unit {i} retained 17 cases. Its serial is L{103*i+7:06d}.\n")
        docs.append(f'{{"tool":"reserve","arguments":{{"unit":{i},"cases":17}}}}\n'
                    f'def remaining_{i}(sent):\n    return {17+i} - sent\n')
    stream = tokens(cli, model, holdout.request("".join(docs), 1))
    size = 512
    # Two fixed, nonoverlapping interior windows from a locally generated token stream.
    # They are not generation requests or long-context scores.
    offsets = [128, 1280]
    if len(stream) < offsets[-1]+size:
        raise ValueError("insufficient development tokens")
    sample = [x for i in offsets for x in stream[i:i+size]]
    out.mkdir()
    save(out/"sample.tokens", sample)
    save(out/"definition.json", dict(stream_sha256=digest(stream), tokens=len(stream), offsets=offsets,
                                     size=size, token_sha256=digest(sample), cli_sha256=sha(cli),
                                     corpus_sha256=hashlib.sha256("".join(docs).encode()).hexdigest(),
                                     model=str(model)))


def routes(base, trial, targets, layers=40):
    shape = (targets, layers, 8)
    left, right = [np.fromfile(p, dtype="u1").reshape(shape) for p in (base, trial)]
    if any((np.diff(np.sort(x, axis=-1), axis=-1) == 0).any() for x in (left, right)):
        raise ValueError("duplicate expert ID")
    overlap = (left[..., :, None] == right[..., None, :]).any(axis=-1).mean(axis=-1)
    return dict(positions=targets, layers=layers, assignments=int(left.size),
                reference_sha256=sha(base), trial_sha256=sha(trial),
                exact_order=float((left == right).all(axis=-1).mean()),
                exact_set=float((overlap == 1).mean()), mean_overlap=float(overlap.mean()),
                layer_overlap=overlap.mean(axis=0).tolist(),
                top1=float((left[..., 0] == right[..., 0]).mean()))


def score(base, trial, ids, vocab, out, *, routing=False):
    if not ids or len(ids)%512:
        raise ValueError("expected complete 512-token windows")
    targets = np.asarray(ids).reshape(-1, 512)[:, 257:].reshape(-1)
    if targets.min() < 0 or targets.max() >= vocab:
        raise ValueError("bad target ids")
    logits = []
    for file in (base, trial):
        if file.stat().st_size != 4*vocab*targets.size:
            raise ValueError("incomplete logit file")
        logits.append(np.memmap(file, mode="r", dtype="<f4", shape=(targets.size, vocab)))
    rows = []
    nll = [0., 0.]
    for i, token in enumerate(targets):
        a, b = [x[i].astype("f8") for x in logits]
        bad = int(np.count_nonzero(~np.isfinite(a)) + np.count_nonzero(~np.isfinite(b)))
        if bad:
            rows.append(dict(row=i, nonfinite=bad))
            continue
        logp = []
        for j, x in enumerate((a, b)):
            center = x-x.max()
            lp = center-np.log(np.exp(center).sum())
            nll[j] -= lp[token]
            logp.append(lp)
        p, q = logp
        err = a-b
        aa, bb = np.linalg.norm(a), np.linalg.norm(b)
        if min(aa, bb) == 0:
            raise ValueError("undefined angular error")
        topa, topb = [set(np.argpartition(x, -5)[-5:]) for x in (a, b)]
        rows.append(dict(row=i, nonfinite=0, max_abs=float(np.abs(err).max()),
                         rel_l2=float(np.linalg.norm(err)/aa), cosine=float(a@b/(aa*bb)),
                         kl=float(np.exp(p)@(p-q)), top1=int(a.argmax() == b.argmax()),
                         top5_overlap=len(topa & topb)/5, reference_nll=float(-p[token]),
                         trial_nll=float(-q[token])))
    bad = sum(r["nonfinite"] for r in rows)
    result = dict(targets=len(rows), vocab=vocab, reference_sha256=sha(base), trial_sha256=sha(trial),
                  nonfinite=bad, rows=rows)
    if routing:
        result["routing"] = routes(base.with_suffix(".routes"), trial.with_suffix(".routes"), len(rows))
    if not bad:
        result.update(reference_ppl=float(np.exp(nll[0]/len(rows))), trial_ppl=float(np.exp(nll[1]/len(rows))))
        for key in ("max_abs", "rel_l2", "cosine", "kl", "top1", "top5_overlap"):
            v = [r[key] for r in rows]
            result[key] = dict(min=min(v), max=max(v), mean=float(np.mean(v)))
    save(out, result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--cli", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--vocab", type=int)
    ap.add_argument("--reference", default="base.bin")
    ap.add_argument("--trial", default="trial.bin")
    ap.add_argument("--out", default="quality.json")
    ap.add_argument("--routing", action="store_true")
    args = ap.parse_args()
    if args.prepare:
        if not args.cli or not args.model:
            ap.error("supply a tokenizer CLI and model")
        prepare(args.cli, args.model, args.folder)
    else:
        if not args.vocab or args.vocab < 5:
            ap.error("supply the full vocabulary size")
        result = score(args.folder/args.reference, args.folder/args.trial,
                       json.loads((args.folder/"sample.tokens").read_text()), args.vocab,
                       args.folder/args.out, routing=args.routing)
        print({k: v for k, v in result.items() if k != "rows"})
