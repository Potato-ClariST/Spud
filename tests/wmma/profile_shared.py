"""Isolated GPU timestamp breakdown. Never merge these samples into throughput."""
import argparse
from pathlib import Path
from report import load, write


def category(n):
    if n in ("p16_gate_up_any_10","p16_gate_up_any_12") or n.startswith(
            ("plan_header_","iq_wide_","iq_lut_","plan_ahead_","fp_skip_","fp_lean_","fp_lut_","fp_fast_",
             "input_fast_")):
        return "iq3_gate_up"
    if n in ("order_sparse","order_rows"):
        return "order_panels"
    if n=="iq3_pack_rows":
        return "tile_pack_vec"
    if n in ("tile_pack_vec","order_panels","p16_pack_pairs","staging.wait_ready"):
        return n
    if n.startswith(("p16_gate_up","extra_skip_","extra_fast_")):
        return "other_gate_up"
    if n.startswith(("p16_down","extra_down_")):
        return "expert_down"
    if n.startswith(("mmq","mmvq","project","p16_q","p16_router","index_scores_wmma")):
        return "other_projections"
    if n.startswith(("prompt_batches","prompt_count","prompt_offsets","prompt_place","prompt_publish","prompt_top8")):
        return "routing"
    if n.startswith(("gqa","gdn","store_kv","rotate","conv_tile","scan_factors","select_pages","compress")):
        return "attention_and_state"
    return "other"


def profile(folder,prefix,sides="AB"):
    rows=[]
    details=[]
    for side in sides:
        out=folder/(prefix+"-costs-1-"+side)
        info=load(out/"run.json")
        for name in info["tasks"]:
            if name=="warm":
                continue
            r=load(out/(name+".json"))
            m=r["worker"]
            flags=load(out/"serve-args.json")
            if "--prefill-costs" not in flags or r["cached"] or r["exclusions"]:
                raise ValueError(name)
            p=m["prefill_costs"]
            if p["invalid_times"] or p["skipped_launches"] or p["windows"]!=p["sampled_windows"]:
                raise ValueError("invalid timestamp or incomplete coverage")
            identity=dict(run=out.name,task=name,arm=side,prompt=r["prompt"],measured_rows=p["rows"],
                          exe_sha256=r["exe_sha256"],input_sha256=r["input_sha256"])
            groups={}
            calls=0
            for k,v in p["kernels"].items():
                tag=category(k)
                calls+=v["calls"]
                groups[tag]=groups.get(tag,0.)+v["gpu_us"]
                details.append(dict(identity,kernel=k,category=tag,**v))
            prefill_us=m["mtp"]["prefill_s"]*1e6
            total=sum(groups.values())
            # serve/api/reply.rs uses prompt-cached, including the hand-off token.
            elapsed_us=(m["prompt"]-m["cached"])*1e6/r["prefill_tps"]
            ops=groups.get("iq3_gate_up",0.)
            matrix=ops+sum(groups.get(k,0.) for k in ("other_gate_up","expert_down","other_projections"))
            entries=dict(identity,calls_plus_waits=calls,marker_us=p["marker_us"],buffers=p["buffer_bytes"],
                         mtp_prefill_us=prefill_us,measured_prefill_us=elapsed_us,
                         gpu_classified_us=total,unattributed_us=elapsed_us-total,
                         iq3_ratio=ops/elapsed_us,matrix_ratio=matrix/elapsed_us,
                         iq3_2x_bound=elapsed_us/(elapsed_us-.5*ops),
                         matrix_2x_bound=elapsed_us/(elapsed_us-.5*matrix),
                         weight_bytes=m["prefill_stream"]["weight_bytes"],hardware_pcie_bytes=None)
            entries.update({k+"_us":v for k,v in groups.items()})
            rows.append(entries)
    n=len(rows)//len(sides)
    if not n or len(rows)%len(sides) or any(
        rows[i%n]["input_sha256"]!=b["input_sha256"] or rows[i%n]["task"]!=b["task"]
        or b["arm"]!=sides[i//n] for i,b in enumerate(rows)):
        raise ValueError("unpaired profiling inputs")
    return rows,details


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--prefix",default="compare")
    ap.add_argument("--sides",choices=["AB","ABC"],default="AB")
    a=ap.parse_args()
    for tag,rows in zip(("groups","kernels"),profile(a.folder,a.prefix,a.sides)):
        write(a.folder/(a.prefix+"-profile-"+tag+".csv"),rows)
