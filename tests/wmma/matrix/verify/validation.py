"""Verify request identity, dispatch, delivery and active worker state in the raw runs."""
from pathlib import Path
import sys
from summarize import load, row, write


def verify(raw,out):
    reference=None
    runs=[]
    for group,count in [("rust-H",4),("rust-extra",2),("rust-I",4)]:
        root=raw/group
        p=load(root/"plan.json")
        base=p["order"][0]
        if not (p["complete"] and p["unchanged"] and len(p["order"])==count):
            raise ValueError(group)
        for i,order in enumerate(p["order"]):
            if order!=base[::1 if i%2==0 else -1]:
                raise ValueError("non-alternating order")
            for arm in order:
                folder=root/(str(i+1)+arm)
                record=load(folder/"rust.json")
                values=row(folder,"rust",record)
                ident=tuple(values[k] for k in ("request","input","output","answer","prompt","generated",
                    "delivered","finish","profile","gpu_experts","ctx","kv","paired_mmq","vocab",
                    "proposed","accepted","verified","rounds","shortlist","full","workspace","packed_kv"))
                if reference is None:
                    reference=ident
                if not (reference==ident and all(ident) and values["valid"] and values["cached"]==0
                        and values["prompt"]==69999 and values["delivered"]==2919 and values["mode"]=="mtp-2"
                        and values["sample_count"]>0 and len(record["arrivals"])==values["delivered"]):
                    raise ValueError(folder)
                lines=(folder/"live/worker.log").read_text(encoding="utf8").splitlines()
                kernels={line.split('"')[1] for line in lines if line.startswith("Prompt schedule ")}
                policy=[s for s in lines if s.startswith("Verification policy ")]
                if arm in ("H","I") and not (
                    kernels=={"si8d_panel","si8u_cols","gdnx_fac","convx_stream","gqax_shared_mixed","gqax_shared_stream"}
                    and len(policy)==2 and "ways: 32," in policy[0] and "fit: true" in policy[1]
                    and "q6: true" in policy[1] and "q5: false" in policy[1] and values["restored"]>0):
                    raise ValueError("runtime drift: "+str(folder))
                runs.append(dict(group=group,arm=arm,pair=i+1,output=values["output"],
                    binary=values["binary"],schedule=",".join(sorted(kernels)) or "legacy",
                    deliveries=values["delivered"],restored=values["restored"],samples=values["sample_count"]))
    write(out,runs)


if __name__=="__main__":
    verify(*map(Path,sys.argv[1:]))
