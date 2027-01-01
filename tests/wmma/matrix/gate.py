"""Seed an isolated reference, then run the unmodified project speed gate."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from session import configure, environment, load, q4, save, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("exe", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--case", choices=["muse", "nano", "iq3", "iq4", "gs", "q4"], default="muse")
    p.add_argument("--matrix")
    p.add_argument("--draft-vocab", choices=["adaptive","full","hybrid","compose16","compose32","compose48","compose64","compose92","rank32","rank48","alias48"])
    p.add_argument("--draft-code", type=Path)
    p.add_argument("--implicit", action="store_true", help="copy private state without injecting matrix or preload switches")
    p.add_argument("--preload-stream",action="store_true",help="stage while verifying in the private worker")
    p.add_argument("--expert-prior", type=Path, help="copy a development-only prompt history and its decode sibling into a private worker")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--seed-round", type=int)
    mode.add_argument("--long-round", type=int)
    a = p.parse_args()
    if a.implicit and (a.matrix or a.preload_stream):
        p.error("--implicit cannot inject a matrix or streaming override")
    root = a.root.resolve()
    if a.case in ("iq4","gs"):
        cfg = load(root/"v35.json")
        case = load(root/"formal.json")["cases"][f"r1-b-{a.case}-auto"]
        saved = root/"short-gate"/(a.case+".json")
        base = {"SPUD_I8_PREFILL": "off"}
        local = root/"private"
        profile = local/"Spud/profiles/v2"/(load(saved)["profile_key"]+".json")
        if load(profile)["environment"] != case["cmd"][7] or load(saved)["model"] != Path(case["model"]).name:
            raise ValueError("saved placement key drift")
    else:
        cfg, case, base, saved, profile, local = environment(root, a.case)
    if not Path(case["model"]).is_absolute():
        case = dict(case, model=str((root.parents[1]/case["model"]).resolve(strict=True)))
    env = {} if a.implicit else dict(base)
    if a.draft_vocab:
        if a.case != "iq3":
            p.error("draft vocabulary gate requires the Q6_K IQ3 profile")
        env["SPUD_BENCH_MTP_VOCAB"] = a.draft_vocab
        if a.draft_vocab.startswith(("rank", "alias")):
            if not a.draft_code:
                p.error("ranked vocabulary needs --draft-code")
            env["SPUD_BENCH_MTP_CODE"] = str(a.draft_code.resolve(strict=True))
    if a.matrix:
        env["SPUD_BENCH_MATRIX"] = a.matrix
    # Collect delivery endpoints for independent memory probes only.
    # Leave the standard gate and baseline update path unchanged.
    if a.long_round:
        env["SPUD_BENCH_TOKEN_EVENTS"]="1"
    out = a.out.resolve()
    out.mkdir(parents=True)
    extra = []
    priors = {}
    if a.implicit or a.expert_prior:
        private = out / "private"
        clone = private / profile.relative_to(local)
        clone.parent.mkdir(parents=True)
        shutil.copyfile(profile, clone)
        local = private
    if a.expert_prior:
        for kind in ("v1", "decode-v1"):
            source = a.expert_prior.parent.parent / kind / a.expert_prior.name
            dest = private / "Spud/expert-history" / kind / source.name
            dest.parent.mkdir(parents=True)
            shutil.copyfile(source, dest)
            priors[kind] = sha(source)
        if not a.implicit:
            extra = ["--preload-rows", "384"]
        hint = a.expert_prior.parent.parent / "tile-v1" / (a.expert_prior.stem + ".stamp")
        if hint.exists():
            target = private / "Spud/expert-history/tile-v1" / hint.name
            target.parent.mkdir(parents=True)
            shutil.copyfile(hint, target)
            priors["tile-v1"] = sha(hint)
            if not a.implicit:
                extra.append("--resume-tile")
    configure(env, local)
    state = out / "reference.json"
    info = dict(argv=sys.argv, start=time.time(), case=case, env=env, exe=sha(a.exe),
                profile=sha(profile), saved=sha(saved), runs=[])
    if priors:
        info["prior"] = priors
    if a.reference:
        shutil.copyfile(a.reference, state)
        info["reference"] = sha(state)
    save(out/"plan.json", info)
    common = ["--family", case["family"], "--model", case["model"], "--cli", str(a.exe.resolve())]
    opts = ["--environment", case["cmd"][7]]
    if a.preload_stream:
        if not a.expert_prior or a.case!="nano":
            raise ValueError("stream trial needs a Nano development prior")
        extra.append("--preload-stream")

    def run(key, program, flags):
        cmd = [sys.executable, "-B", "-u", "tests/"+program+".py", *map(str, flags)]
        diag = out / (key+"-diag")
        diag.mkdir()
        item = dict(cmd=cmd, start=time.time())
        info["runs"].append(item)
        save(out/"plan.json", info)
        with (out/(key+".log")).open("xb") as log, q4.sensors(cfg, diag):
            item["rc"] = subprocess.run(cmd, stdout=log, stderr=log).returncode
        item["elapsed"] = time.time()-item["start"]
        save(out/"plan.json", info)
        print(key, item["rc"], round(item["elapsed"], 2), flush=True)
        if item["rc"]:
            raise RuntimeError("inspect "+str(out/(key+".log")))

    try:
        if a.seed_round or a.reference:
            flags = ["--gate", state] if a.reference else ["--quick"]
            run("quick", "bench_long_tasks", ["--engine", "spud", *common, "--out", out/"quick",
                *flags, *extra, "--", *opts, "--trust-verified"])
        if a.seed_round or a.long_round:
            run("long", "bench_long_holdout", [*common, "--out", out/"long", "--round",
                a.seed_round or a.long_round, *opts, *extra, "--", "--trust-verified"])
        if a.seed_round:
            run("seed", "speed_gate", ["--state", state, "--quick", out/"quick",
                "--holdout", out/"long/holdout.json"])
        if a.reference:
            print(load(out/"quick/gate.json")["decision"])
    finally:
        info["unchanged"] = sha(profile) == info["profile"] and sha(saved) == info["saved"]
        info["end"] = time.time()
        save(out/"plan.json", info)
        if not info["unchanged"]:
            raise ValueError("reference or optimizer profile changed")


if __name__ == "__main__":
    main()
