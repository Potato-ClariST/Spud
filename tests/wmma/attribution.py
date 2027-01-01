"""Direct paired contrasts. Same inputs, same teacher forcing, never an additive decomposition."""
import argparse
import json
from pathlib import Path

from quality import score
from report import load,write


def compare(root):
    ids = json.loads((root/"sample.tokens").read_text())
    output = root/"contrasts"
    output.mkdir(exist_ok=True)
    def contrasts():
        for prefix in ("", "forced-"):
            for mode in ("e4","w","x","both","ds"):
                yield prefix+"i8",prefix+mode
        for mode in ("base","i8","ds","w","x","both","legacy"):
            yield "forced-"+mode,mode
    for a,b in contrasts():
        path = output/(a+"--"+b+".json")
        if path.exists():
            m = load(path)
        else:
            m = score(root/(a+".bin"),root/(b+".bin"),ids,248320,path,routing=True)
        route = m["routing"]
        if a.startswith("forced-") and b.startswith("forced-") and route["exact_order"] != 1:
            raise ValueError("route control drift")
        if m["nonfinite"] or m["targets"] != len(ids)//512*255:
            raise ValueError("invalid diagnostic scores")
        print(a,b,m["rel_l2"]["max"],m["kl"]["mean"],flush=True)
        yield dict(reference=a,probe=b,positions=m["targets"],reference_sha256=m["reference_sha256"],
                   probe_sha256=m["trial_sha256"],max_abs=m["max_abs"]["max"],max_rel_l2=m["rel_l2"]["max"],
                   mean_rel_l2=m["rel_l2"]["mean"],min_cosine=m["cosine"]["min"],mean_kl=m["kl"]["mean"],
                   top1_pct=m["top1"]["mean"]*100,top5_pct=m["top5_overlap"]["mean"]*100,
                   reference_ppl=m["reference_ppl"],probe_ppl=m["trial_ppl"],route_top1_pct=route["top1"]*100,
                   route_top8_pct=route["mean_overlap"]*100)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    args = ap.parse_args()
    write(args.folder/"code-contrasts.csv",list(compare(args.folder)))
