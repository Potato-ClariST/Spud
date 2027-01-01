"""Split repeated dense symbols by verified layer order. Diagnostic events only."""
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from statistics import median
import json
import sys

from stats import save, summarize

# Muse IQ3_XXS fixture. Never infer a kernel role from its duration.
SEQUENCE = (
    ("attn_q", "sp_iq2s_direct"),
    ("attn_k", "sp_iq2s_split7"),
    ("attn_v", "mmvq_q4"),
    ("attn_gate", "sp_iq3_decode_native"),
    ("attn_output", "sp_iq3s_direct"),
    ("ffn_gate+ffn_up", "sp_iq3_decode_native"),
    ("ffn_down", "sp_iq3_decode_spread_single"),
)
BLOCK = {"Q5_K":176, "IQ3_XXS":98, "IQ3_S":110, "IQ2_S":82, "Q4_K":144}


def weights(source):
    tensors = json.loads(source.read_bytes())["muse"]["tensors"]
    counts = Counter()
    for name, (enc, dims, _) in tensors.items():
        if dims[1] == 1 or name == "token_embd.weight":
            continue
        assert dims[0] % 256 == 0
        role = name.split(".")[-2]
        if role in ("ffn_gate","ffn_up"):
            role = "ffn_gate+ffn_up"
        counts[role] += prod(dims)//256 * BLOCK[enc]
    return counts


def rows(path, sizes):
    groups = defaultdict(list)
    for text in path.read_text().splitlines():
        if "STEP {" not in text:
            continue
        row = json.loads(text.split("STEP ",1)[1])
        if row["variant"] != 2 or not row["kernels"]:
            continue
        costs = Counter()
        matrices = [*SEQUENCE]*52 + [("output","mmvq_q5")]
        expected = {v for _,v in matrices}
        i = 0
        for kernel, elapsed in row["kernels"]:
            if kernel in expected:
                role, name = matrices[i]
                if name != kernel:
                    raise ValueError((i,kernel,name))
                i += 1
            elif "norm" in kernel or "residual" in kernel:
                role = "normalization"
            elif kernel.startswith(("dec_merge", "op_wave", "dec_position", "op_rope")):
                role = "attention_position_merge"
            elif kernel.startswith(("op_top", "op_draw")):
                role = "sampling"
            else:
                role = kernel
            costs[role] += elapsed
        if i != len(matrices):
            raise ValueError("projection count")
        costs["total"] = sum(costs.values())
        costs["matrices"] = sum(costs[k] for k in sizes)
        costs["ffn"] = costs["ffn_gate+ffn_up"] + costs["ffn_down"]
        groups[row["prefix"],row["greedy"]].append(costs)
    sizes["matrices"] = sum(sizes.values())
    sizes["ffn"] = sizes["ffn_gate+ffn_up"]+sizes["ffn_down"]
    for (prefix, greedy), samples in groups.items():
        total = median(x["total"] for x in samples)
        for name in sorted(set().union(*samples)):
            us = [x[name] for x in samples]
            share = median(us)/total
            record = dict(prefix=prefix, greedy=greedy, role=name, n=len(us),
                          share_pct=100*share, logical_bytes=sizes.get(name,"N/A"),
                          implied_GB_s=sizes[name]/median(us)/1000 if name in sizes else "N/A")
            summarize(record,"us",us)
            for faster in (10,25,50,100):
                record[f"limit_{faster}_pct"] = 100*(1/(1-share*faster/(100+faster))-1)
            yield record


if __name__ == "__main__":
    source, trace, dest = map(Path,sys.argv[1:])
    save(dest,list(rows(trace,weights(source))))
