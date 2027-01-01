"""Compile only the four manually reviewed regression snippets against the question's verify."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess

from report import load, sha, write


# Never compile an unseen completion. Refuse changes to both source and snippets.
SNIPPETS={
    "fixed-speed-1-B":"ff534a4d725defe6bdefd104af5e2ad7f32e2ccf69db3e1554d65a8d137b924b",
    "fixed-speed-1-C":"6fdd02f940490637d70dbf148a12ada176c10144e310c42b6f8059b4af2a3394",
    "gs-speed-1-B":"a0d24055ad813e2893d205022f9215a84a8eb00f4889e1df3e23d011d9496e71",
    "gs-speed-1-C":"c59d2e89fbba499e91ef245a18a4e43a4a3874b81e569495bab4925a77626faf"
}
QUESTION="51ef47d9d214611c94fcddf2e48bbb038c36a5d70fc939cb7c19d7258c4090d8"
FUNCTION="ad0866c4a11acfad70c930a92505d40ff7f4f77dccf8aca487569ffdef44457c"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def source(folder):
    prompt=load(folder/"inputs.json")["rust"]["body"]["messages"][-1]["content"]
    raw=load(folder/"rust.json")
    snippet=raw["answer"].split("```rust\n")[-1].split("```")[0]
    if digest(prompt)!=QUESTION or digest(snippet)!=SNIPPETS[folder.name]:
        raise ValueError("review new code before compiling")
    verify=re.search(r"fn verify\([\s\S]*?\n\}",prompt).group()
    if digest(verify)!=FUNCTION:
        raise ValueError("verify changed")
    chat="\n".join(re.findall(r"pub const (?:START|END|IM_END): u32 = \d+;",prompt))
    chat+="\n"+re.search(r"pub fn terminal\(id: u32\)[\s\S]*?\n\}",prompt).group()
    code="mod chat {\n"+chat+"\n}\nmod mtp {\nuse anyhow::{ensure, Result};\nuse crate::chat::terminal;\n"+verify
    if "mod tests {" in snippet:
        code+="\n"+snippet
    else:
        code+="\n#[cfg(test)]\nmod tests {\nuse super::verify;\n"+snippet+"\n}"
        if "use super::" in snippet:
            code=code.replace("mod tests {\nuse super::verify;\n","mod tests {\n",1)
    return code+"\n}\n",raw


def check(root,diagnose=False):
    dest=root/"iqfix"/("rust-type-diagnostic" if diagnose else "rust-isolated")
    dest.mkdir()
    (dest/"src").mkdir()
    (dest/"Cargo.toml").write_text('[package]\nname="spud-verify-probe"\nversion="0.0.0"\nedition="2024"\n'
                                    '[workspace]\n[dependencies]\nanyhow="=1.0.104"\n')
    rows=[]
    for name in SNIPPETS:
        if diagnose and not name.endswith("-C"):
            continue
        code,raw=source(root/"iqfix"/name)
        if diagnose:
            if name.startswith("fixed"):
                old="let mut asked = vec![];"
                new="let mut asked: Vec<u32> = vec![];"
            else:
                old="// second_tested\n}"
                new="// second_tested\n    Ok(())\n}"
            if code.count(old)!=1:
                raise ValueError("review type-only modification")
            code=code.replace(old,new)
        original=dest/(name+".rs")
        original.write_text(code,encoding="utf8")
        (dest/"src/lib.rs").write_bytes(original.read_bytes())
        log=dest/(name+".log")
        command=["cargo","test","--lib","--offline","-j","1","--target-dir",str(dest/"target"),
                 "--","--test-threads=1"]
        with log.open("xb") as stream:
            rc=subprocess.run(command,cwd=dest,stdout=stream,stderr=stream).returncode
        text=log.read_text(encoding="utf8",errors="replace")
        if "test result: ok. 1 passed" in text and rc==0:
            state="passed"
        elif "test result: FAILED. 0 passed" in text and rc:
            state="assertion failure"
        elif "error[E" in text and rc:
            state="compile error"
        else:
            raise ValueError("review compiler log "+str(log))
        print(name,state,rc,flush=True)
        rows.append(dict(run=name,answer_sha256=raw["answer_sha256"],state=state,exit_code=rc,
                         verify_sha256=FUNCTION,snippet_sha256=SNIPPETS[name],source_sha256=sha(original),
                         log_sha256=sha(log),scope="after type-only change" if diagnose else "isolated verify with test module"))
    write(dest/"answers.csv",rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--diagnose",action="store_true",help="Separate from the original answer grades")
    args=ap.parse_args()
    check(args.root.resolve(),args.diagnose)
