"""Export only labelled, aggregate or fingerprinted prefill evidence."""
import argparse
from pathlib import Path

from tables import safe_copy


def export(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    paths={
        "schedule":"L0-schedule2/schedule",
        "schedule-isa":"L0-schedule2/schedule-isa",
        "live-gates":"intpref/real-l0/live",
        "live-gates-isa":"intpref/linked/linked-isa",
        "composite":"intpref/composite-pass/composite",
        "composite-isa":"intpref/composite/composite-isa",
        "batches":"intpref/allslabs/batches",
        "batches-check":"intpref/v-hold/batches",
        "shared-isa":"sharedpref/linked/linked-isa",
        "next-ops":"sharedpref/next-measure/batches",
        "next-ops-isa":"sharedpref/next-measure/isa",
        "linked-ops":"overlap/check-linked/batches",
        "linked-ops-isa":"overlap/check-linked/isa",
        "linked-control-isa":"overlap/linked/linked-isa",
        "prefill-gates":"overlap/gate-records",
        "prefill-teacher":"overlap/teacher",
        "prefill-teacher-sections":"overlap/grouped-sections",
        "prefill-startups":"overlap/prefill-startups",
        "layers-order":"overlap/order-review/order",
        "layers-launches":"overlap/order-review/launches",
        "layers-trace":"overlap/trace-counts",
        "fair-standalone":"overlap/fair-compact/fair",
        "fair-standalone-isa":"overlap/fair-compact/isa",
        "fair-linked":"iqfix/fair-linked/fair",
        "fair-linked-isa":"iqfix/fair-linked/isa",
        "iqfix-runs":"iqfix/reports/fixed-speed-runs",
        "iqfix-pairs":"iqfix/reports/fixed-pairs",
        "iqfix-summary":"iqfix/reports/fixed-summary",
        "iqfix-audit":"iqfix/reports/fixed-audit",
        "iqfix-gs-runs":"iqfix/reports/gs-speed-runs",
        "iqfix-gs-pairs":"iqfix/reports/gs-pairs",
        "iqfix-gs-summary":"iqfix/reports/gs-summary",
        "iqfix-gs-audit":"iqfix/reports/gs-audit",
        "challenge":"iqfix/last-ops/challenge",
        "challenge-isa":"iqfix/last-ops/isa",
        "extra-fp16":"iqfix/extra-ops/extra",
        "extra-fp16-isa":"iqfix/extra-ops/isa",
        "down-fp16":"iqfix/down-ops/down",
        "down-fp16-isa":"iqfix/down-ops/isa",
        "direct-isa":"direct/isa-check",
        "direct-linked":"direct/replay/linked",
        "direct-trace":"direct/trace-runs",
        "direct-full-trace":"direct/full-trace",
        "direct-profile-groups":"direct/direct-profile-groups",
        "direct-profile-kernels":"direct/direct-profile-kernels",
        "direct-format-probes":"direct/probe-format",
        "iqfix-rust-tests":"iqfix/rust-isolated/answers",
        "iqfix-rust-diagnosis":"iqfix/rust-type-diagnostic/answers",
        "direct-runs":"direct/speed-runs",
        "direct-pairs":"direct/speed-pairs",
        "direct-summary":"direct/speed-summary",
        "direct-audit":"direct/speed-audit",
        "iqfix-costs":"iqfix/reports/fixed-costs-runs",
        "iqfix-trace":"iqfix/trace-counts",
        "iqfix-profile-groups":"iqfix/fixed-profile-groups",
        "iqfix-profile-kernels":"iqfix/fixed-profile-kernels",
    }
    for name in ("runs","pairs","summary","dispatch"):
        paths["shared-"+name]="sharedpref/reports/shared-"+name
        paths["layers-"+name]="overlap/results/layers-"+name
    for name in ("groups","kernels"):
        paths["shared-profile-"+name]="sharedpref/compare-profile-"+name
        paths["layers-profile-"+name]="overlap/compare-profile-"+name
    for lab,variants in (("sharedpref",("off-control","shared-control","quant-control")),
                         ("overlap",("full","iq3s","late","last","same","mixed"))):
        for tag in variants:
            for part in ("summary","milestones","layers"):
                paths[f"routes-{tag}-{part}"]=f"{lab}/{tag}/{part}"
    for name,p in paths.items():
        path=root/(p+".csv")
        if path.is_file():
            safe_copy(path,dest/(name+".csv"))
        else:
            print("pending",p)
    for source,name in (
        ("quality/fixed-prefill.csv","fixed-prefill.csv"),
        ("packing/affine/scale_feasibility.json","scale-feasibility.json"),
        ("packing/affine/cpu_metrics.csv","affine-cpu.csv"),
        ("unpack/next/isa.csv","iq-next-isa.csv"),
        ("packing/affine/share/isa.csv","affine-isa.csv"),
        ("quality/rust-review/answers.csv","rust-review.csv"),
    ):
        safe_copy(Path("target/agent-"+source),dest/name)
    if (root/"iqfix/choice.json").is_file():
        safe_copy(root/"iqfix/choice.json",dest/"iqfix-choice.json")
    if (root/"direct/dispatch.json").is_file():
        safe_copy(root/"direct/dispatch.json",dest/"direct-dispatch.json")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("dest",type=Path)
    a=ap.parse_args()
    export(a.root,a.dest)
