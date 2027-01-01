"""Enable the same grouped prefill policy as the streamed Qwen4 worker, only in its isolated unit test."""
import argparse
import difflib
import json
from pathlib import Path
import shutil

from replay import sha


def stage(src,dst):
    root=Path("target").resolve()
    if (src.is_symlink() or not src.resolve().is_relative_to(root) or
        not dst.resolve().is_relative_to(root) or dst.resolve().is_relative_to(src.resolve()) or dst.exists()):
        raise ValueError("retain the unmodified isolated engine")
    manifest=json.loads((src/"experiment-sha.json").read_text())
    for filename,fingerprint in manifest.items():
        if sha(src/filename)!=fingerprint:
            raise ValueError("unexpected source change "+filename)
    shutil.copytree(src,dst)
    name="crates/spud/src/resident/mtp/tests/fixed_window.rs"
    file=dst/name
    before=code=file.read_text(encoding="utf8")
    for old,new in [
        ("    let opts = crate::resident::tests::resident_options", "    let mut opts = crate::resident::tests::resident_options"),
        ('        "2700",','        "3200",'),
        ('    let pack = Model::open', '''    opts.limits.kernels = crate::plan::automatic::streamed(
        crate::plan::KvValue::Q8, false, crate::plan::Kernels::default()
    );
    let pack = Model::open'''),
        ('    let mut mtp = Mtp::load', '''    ensure!(rt.gpu.policy.gpu_prompt_groups && rt.gpu.policy.prompt16 && rt.gpu.quant.is_some());
    eprintln!("Grouped prefill, policy {:?}", serde_json::to_string(&plan.kernels)?);
    let mut mtp = Mtp::load'''),
    ]:
        if code.count(old)!=1:
            raise ValueError("review "+old)
        code=code.replace(old,new)
    file.write_text(code,encoding="utf8")
    (dst/"teacher.patch").write_text("".join(difflib.unified_diff(
        before.splitlines(True),code.splitlines(True),"shared/"+name,"teacher/"+name)),encoding="utf8")
    manifest[name]=sha(file)
    manifest["teacher.patch"]=sha(dst/"teacher.patch")
    # In the test-only copy, log after the HIP launch. Preparation may otherwise
    # overstate actual dispatch if the pending transfer is not consumed.
    launch="crates/spud/src/resident/weights/quant/prefill_trial.rs"
    file=dst/launch
    before=file.read_text(encoding="utf8")
    marker="    Ok(true)\n}\n\n#[allow(clippy::too_many_arguments)]\nfn prepare("
    if before.count(marker)!=1:
        raise ValueError("review launch trace")
    code=before if 'eprintln!("i8-prefill launched ' in before else before.replace(marker,'''    if options().trace {
        eprintln!("i8-prefill launched {kernel:?} tokens={tokens} pairs={n}");
    }
'''+marker)
    file.write_text(code,encoding="utf8")
    diff=dst/"teacher-trace.patch"
    diff.write_text("".join(difflib.unified_diff(
        before.splitlines(True),code.splitlines(True),"shared/"+launch,"teacher/"+launch)),encoding="utf8")
    manifest[launch]=sha(file)
    manifest[diff.name]=sha(diff)
    (dst/"teacher-sha.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    stage(a.source,a.dest)
