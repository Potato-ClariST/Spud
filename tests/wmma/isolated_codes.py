"""Build a separate test checkout. No edits to the approved source, engine, profile or gate."""
import argparse
import difflib
import json
from pathlib import Path
import shutil
import subprocess

from replay import sha


def stage(path, panels=False):
    if path.exists() or not path.resolve().is_relative_to(Path("target").resolve()):
        raise ValueError("choose a fresh directory inside target")
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
         "Cargo.lock", "Cargo.toml", "tools", "third_party", "crates", "build", "tests", "README.md", "LICENSE"]
    ).decode("utf8").split("\0")
    path.mkdir()
    for entry in paths:
        if not entry:
            continue
        src = Path(entry)
        if src.is_symlink() or not src.is_file():
            raise ValueError(f"expected regular file {entry}")
        dest = path/src
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    root = path/"crates"/"spud"
    shutil.copyfile("tests/wmma/code_products.hpp", root/"code_products.hpp")
    diffs = []
    def edit(name, replacements):
        file = root/name
        before = text = file.read_text(encoding="utf8")
        for old, new in replacements:
            if text.count(old) != 1:
                raise ValueError(f"review stale patch for {name} at {old[:48]}")
            text = text.replace(old, new)
        file.write_text(text, encoding="utf8")
        diffs.extend(difflib.unified_diff(before.splitlines(True), text.splitlines(True),
                                          "original/"+name, "experiment/"+name))

    edit("prompt16_formats.hip", [('#include "wmma_window.hpp"',
                                   '#include "wmma_window.hpp"\n#include "code_products.hpp"')])
    if panels:
        # No changes to the original engine, independent calibration executable or sealed tree.
        generated = "".join(
            f"\nKERNEL __launch_bounds__(128) void code_i8p_{q}(const unsigned char* w, "
            f"const block_q8_1* x, float* y, U k, U r, U n) {{ codes::run<{q},codes::Integer,8>(w,x,y,k,r,n); }}"
            for q in (3,4,5,6))
        edit("code_products.hpp", [("#undef CODE_PRODUCT", "#undef CODE_PRODUCT"+generated+"\n")])
    edit("build.rs", [('println!("cargo::rerun-if-changed=wmma_window.hpp");',
                       'println!("cargo::rerun-if-changed=wmma_window.hpp");\n'
                       '        println!("cargo::rerun-if-changed=code_products.hpp");')])
    fields = """    code: String,
    pub(super) replay_routes: bool,
    draft: bool,"""
    changes = [
        ("    draft: bool,\n    verify: bool,", fields+"\n    verify: bool,"),
        ("            draft: matches!", """            code: std::env::var("SPUD_CODE_PROBE").unwrap_or_default(),
            replay_routes: std::env::var_os("SPUD_REPLAY_ROUTES").is_some(),
            draft: matches!""")]
    for q in [3, 4, 7, 10, 11, 12, 20]:
        old = f'Some(c"window_e4_{q}")'
        variants = ["i8", "e4", "w", "x", "both"] + (["ds"] if q == 4 else [])
        options = "\n".join(f'                "{mode}" => c"code_{mode}_{q}",' for mode in variants)
        changes.append((old, 'Some(match self.code.as_str() {\n'+options+
                        f'\n                "" | "legacy" => c"window_e4_{q}",\n'+
                        (f'                "ds" => c"code_i8_{q}",\n' if q != 4 else "")+
                        '                _ => return None,\n            })'))
    if panels:
        # Explicit opt-in for the local follow-up. Use only dimensions, role and actual token count.
        changes.append(("        match enc {", """        if self.code == "i8p" {
            return match (draft, enc, k, r, n) {
                (false, Q5_K, 2048, 12288, 3 | 4 | 8) => Some(c"code_i8p_5"),
                (false, Q8_0, 2048, 12288 | 248320, 8) => Some(c"code_i8p_3"),
                (false, Q6_K, 2048, 248320, 8) => Some(c"code_i8p_6"),
                (true, Q4_K, 2048, 6144, 4 | 8) => Some(c"code_i8p_4"),
                _ => None,
            };
        }
        match enc {"""))
        changes.append(("#[test]\nfn trial_requires", """#[test]
fn selective_panels_preserve_fallbacks() {
    let mut policy = WindowTrial::new("both");
    policy.code = "i8p".into();
    for n in 1..=16 {
        assert_eq!(policy.kernel(false,Q5_K,[2048,12288],n).is_some(), matches!(n,3|4|8));
        assert_eq!(policy.kernel(false,Q6_K,[2048,248320],n).is_some(), n == 8);
        assert_eq!(policy.kernel(true,Q4_K,[2048,6144],n).is_some(), matches!(n,4|8));
        assert!(policy.kernel(false,Q5_K,[2048,4096],n).is_none());
        assert!(policy.kernel(true,Q8_0,[2048,6144],n).is_none());
        assert!(policy.kernel(false,Q4_K,[2048,6144],n).is_none());
    }
}

#[test]
fn trial_requires"""))
    edit("src/resident/weights/quant/window_trial.rs", changes)
    edit("src/resident/weights/quant/decode.rs", [
        ("                (if g.window.is_some()\n                    && g.diagnostics.verify_costs.is_some()",
         """                (if g.window.is_some() && g.policy.window_trial.replay_routes && status.size() == 12 * n {
                    3
                } else if g.window.is_some()
                    && g.diagnostics.verify_costs.is_some()""")])
    # Limit route replacement to track=3 windows. Native score computation,
    # normalization and cache placement still run for the selected experts.
    edit("decode.hip", [
        ("    status += blockIdx.x*(track ? 3 : 1);\n    const U id = top8_id(scores), lane = threadIdx.x;",
         """    status += blockIdx.x*(track ? 3 : 1);
    const U native_id = top8_id(scores), lane = threadIdx.x;
    const U id = track == 3 && lane < 8 && native_id != ~0u
        ? U(reinterpret_cast<const Byte *>(status + 1)[lane]) : native_id;""")])
    edit("src/resident/mtp/tests/fixed_window.rs", [
        ("    let mut count = 0;", """    let fixed = env::var_os("SPUD_REPLAY_ROUTES").map(fs::read).transpose()?;
    if let Some(ids) = &fixed {
        ensure!(!serial && ids.len() == tokens.len()/512*255*40*8);
        for row in ids.chunks_exact(8) {
            ensure!(row.iter().enumerate().all(|(pos,id)| !row[..pos].contains(id)));
        }
    }
    let mut count: usize = 0;"""),
        ("            let mut draw = |", """            if let Some(ids) = &fixed {
                let (host, _) = rt.routing.as_mut().context("missing routing storage")?;
                let rows = host.bytes().as_chunks_mut::<12>().0;
                for pos in 0..3 {
                    for layer in 0..40 {
                        let at = ((count+pos)*40+layer)*8;
                        rows[layer*3+pos][4..].copy_from_slice(&ids[at..at+8]);
                    }
                }
            }
            let mut draw = |"""),
        ("                    routes.write_all(ids)?;", """                    if let Some(source) = &fixed {
                        let at = ((count-3+pos)*40+layer)*8;
                        ensure!(ids == &source[at..at+8], "route replay mismatch");
                    }
                    routes.write_all(ids)?;""")])
    (path/"experiment.patch").write_text("".join(diffs), encoding="utf8")
    control = [root/"code_products.hpp", path/"experiment.patch"]
    (path/"experiment-sha.json").write_text(json.dumps({p.name: sha(p) for p in control}), encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--panels",action="store_true")
    args=ap.parse_args()
    stage(args.destination,args.panels)
