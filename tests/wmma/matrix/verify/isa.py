"""Static instructions per kernel, including branches for inactive widths."""
import re
from pathlib import Path
import sys
from summarize import write


def inspect(folder,out):
    candidates={f"{p}_{s}" for p in ("verify_gu","verify_down","window_gu_cache","window_down_cache")
                for s in ("q5","q6")}
    candidates.update("window_groups_recent convx_stream gdnx_fac gqax_shared_stream gqax_shared_mixed si8u_cols si8d_panel".split())
    data=[]
    for f in sorted(folder.glob("*.isa")):
        listing=f.read_text()
        notes=f.with_suffix(".notes").read_text()
        for record in notes.split("  - .args:"):
            props=dict(re.findall(r"^    \.([a-z_0-9]+):\s+([a-zA-Z0-9_]+)\s*$",record,re.M))
            name=props.get("name")
            if name not in candidates:
                continue
            start=listing.index("<"+name+">:")
            symbol=re.compile(r"^[0-9a-fA-F]+ <[^>]+>:",re.M).search(listing,start)
            body=listing[start:symbol.start() if symbol else None]
            data.append(dict(kernel=name,module=f.stem,dot4=body.count("v_dot4"),
                         fp16wmma=body.count("v_wmma_f32_16x16x16_f16"),
                         **{k:int(props[k]) for k in ("vgpr_count","sgpr_count","vgpr_spill_count",
                            "sgpr_spill_count","group_segment_fixed_size","private_segment_fixed_size","wavefront_size")}))
    if {r["kernel"] for r in data}!=candidates:
        raise ValueError(candidates-{r["kernel"] for r in data})
    write(out,data)


if __name__=="__main__":
    inspect(*map(Path,sys.argv[1:]))
