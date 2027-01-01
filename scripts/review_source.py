"""Check the current working files and optionally export a history-free review ZIP."""
import argparse
import hashlib
import posixpath
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
# Only these two lab patches are still read by tracked WMMA comparison drivers.
TOP = {"tests/wmma/overlap.patch", "tests/wmma/share_panel.patch",
       "CHANGELOG.md", "CONTRIBUTING.md", "SUPPORT.md", "DEVELOPMENT.md",
       ".github/pull_request_template.md",
       ".github/ISSUE_TEMPLATE/bug.md", ".github/ISSUE_TEMPLATE/model.md",
       "AGENTS.md", "README.md", "README.zh-HK.md", "ROADMAP.md", "Spud.cmd", "SECURITY.md",
       "THIRD_PARTY.md", "LICENSE", "NOTICE", "Cargo.lock", "Cargo.toml", ".gitignore", ".gitattributes"}
TREES = {"build", "crates", "docs", "scripts", "tests", "third_party", "tools"}
SUFFIXES = set(".cjs .cmd .cpp .cs .css .csv .cuh .h .hip .hpp .html .js .json .jsonl "
               ".md .png .ps1 .py .rs .toml .txt .xaml".split())
# Generated from Markdown. Old PDFs can retain links to private development history.
EXCLUDED = {"docs/kv-experts.zh-HK.pdf", "tests/s9/wiring.patch"}
SENSITIVE = re.compile(
    rb"[A-Z]:[\\/]+(?:AIWorkspace|AI[\\/]+models)[\\/]+|"
    rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|"
    rb"\b(?:github_pat_|gh[pousr]_|hf_|sk-)[a-zA-Z0-9_-]{25,}|"
    rb"https?://[^/\s:@]+:[^/\s@]+@|"
    rb"[A-Z]:[\\/]Users[\\/](?!private[\\/])[^<>\s\\/]+[\\/]", re.I)
LINK = re.compile(r"\[[^\]\n]*\]\(([^)\s]+)\)")


# Explicitly pin the single binary resource used by the GUI and installer.
ICON = "tools/spud-gui/Spud.ico"
ICON_SHA256 = "246166d63b5449ecd7b982b00e268f6d89c4de1580898b4bf996a4ae44facc25"


def check_file(name, data):
    p = PurePosixPath(name)
    if (not p.parts or p.as_posix() != name or p.is_absolute() or "\\" in name or ":" in name
            or ".." in p.parts or any(part.endswith((" ", ".")) for part in p.parts)):
        raise ValueError(f"Invalid relative path {name!r}")
    if name == ICON:
        if data is not None and hashlib.sha256(data).hexdigest() != ICON_SHA256:
            raise ValueError("Review the changed Spud icon before packaging")
        return
    is_workflow = (len(p.parts) == 3 and p.parts[:2] == (".github", "workflows")
                   and p.suffix == ".yml")
    if name not in TOP and name not in {"third_party/rust-dependencies.tsv", "tools/spud-gui/app.manifest"} and not is_workflow:
        if (p.parts[0] not in TREES or any(part.startswith(".") for part in p.parts)
                or (p.suffix not in SUFFIXES and p.name not in {"LICENSE", "NOTICE"})
                or (p.suffix == ".png" and not name.startswith("tools/spud-gui/preview-"))):
            raise ValueError(f"Unexpected source file {name}")
    if data is None:  # Validate the path before opening it.
        return
    scan = data
    if name == "tools/spud-gui/tests/DownloadTests.cs":
        # Intentionally malformed URL in the downloader rejection tests.
        scan = scan.replace(b"https://" + b"u:p@example.invalid/", b"")
    if SENSITIVE.search(scan):
        raise ValueError(f"Review local path or possible credential in {name}")
    if p.suffix != ".png":
        if b"\0" in data:
            raise ValueError(f"Unexpected binary {name}")
        data.decode("utf-8-sig")


def broken_links(files):
    targets = set(files)
    for name in files:
        targets.update(str(parent) for parent in PurePosixPath(name).parents)
    for name, data in files.items():
        if not name.endswith(".md"):
            continue
        for link in LINK.findall(data.decode()):
            path = unquote(link.partition("#")[0].partition("?")[0])
            if path and ":" not in path:
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), path))
                if target not in targets:
                    yield f"{name} -> {link}"


def collect(extra):
    raw = subprocess.check_output(["git", "ls-files", "-z", "--cached"], cwd=ROOT)
    names = set(raw.decode().split("\0")) - {""}
    if extra:
        names.update(extra.read_text(encoding="utf-8-sig").splitlines())
    files = {}
    if names & EXCLUDED:
        raise ValueError(f"Private or obsolete files included: {sorted(names & EXCLUDED)}")
    for name in sorted(names):
        check_file(name, None)
        path = ROOT / name
        if path.resolve(strict=True) != path or path.is_symlink() or path.stat().st_size > 2**20:
            raise ValueError(f"Review linked or oversized file {name}")
        data = path.read_bytes()
        check_file(name, data)
        files[name] = data
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("Paths collide on Windows")
    return files


# Public snapshots keep the model test fixtures but leave the private research
# archive, machine-specific profiles and development timeline in the source repo.
PUBLIC_GUIDES = {
    "README.md", "README.zh-HK.md", "CHANGELOG.md", "DEVELOPMENT.md", "CONTRIBUTING.md", "AGENTS.md",
    "SECURITY.md", "THIRD_PARTY.md", "SUPPORT.md", "docs/models.md", "docs/models.zh-HK.md",
    "docs/models/muse.md", "docs/models/muse.zh-HK.md",
    "docs/models/qwen4.md", "docs/models/qwen4.zh-HK.md",
    "docs/models/nemochonk.md", "docs/models/nemochonk.zh-HK.md", "docs/api.md",
    "docs/architecture.md", "docs/benchmarks.md", "docs/troubleshooting.md",
    "docs/configuration.md", "docs/upstream-provenance.md", "docs/current.md",
    "docs/context-guide.md", "docs/handoff.md", "docs/project-map.json",
}
FIXTURES = {
    "results/hardware-plan-v0.1.0.csv", "results/p0-auto.json",
    "results/zh-depth-prompts.json", "results/gfx1201-trial/fixed-prefill.csv",
    "results/gfx1201-pipeline/modules.csv", "results/gfx1201-pipeline/gqa-captures.csv",
    "results/gfx1201-pipeline/l0-gqa.csv", "results/gfx1201-residency-policy/linked.csv",
    "results/gfx1201-residency-policy/projections.csv",
    "results/gfx1201-residency-policy/precision.csv",
}


def public_files(files):
    keep = PUBLIC_GUIDES | {"docs/" + name for name in FIXTURES}
    missing = keep.difference(files)
    if missing:
        raise ValueError(f"Missing release inputs: {sorted(missing)}")
    result = {}
    for name, data in files.items():
        if name.startswith("docs/") or name.endswith(".md"):
            if name not in keep and not name.startswith(("third_party/", ".github/")):
                continue
        if name.startswith("tools/spud-gui/preview-"):
            continue  # Old preview images carry private build numbers.
        result[name] = data

    # Preserve provenance and external references. Historical report titles
    # remain readable when the underlying lab notebooks are not distributed.
    path = "docs/upstream-provenance.md"
    def reference(match):
        link = match.group(1)
        local = unquote(link.split("#", 1)[0])
        if local and ":" not in local:
            target = posixpath.normpath(posixpath.join("docs", local))
            if target not in result and not any(f.startswith(target + "/") for f in result):
                return match.group(0).split("](", 1)[0][1:]
        return match.group(0)
    result[path] = LINK.sub(reference, result[path].decode()).encode()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-list", type=Path, help="Reviewed additional paths, one per line")
    parser.add_argument("--zip", type=Path, help="New local archive for review")
    parser.add_argument("--public", action="store_true", help="Select the public source and test fixtures")
    args = parser.parse_args()
    files = collect(args.include_list)
    if args.public:
        files = public_files(files)
    errors = list(broken_links(files))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Reviewed {len(files)} working files. Git history excluded.")
    if "LICENSE" not in files:
        print("Review only. No project LICENSE selected.")
    if args.zip:
        with zipfile.ZipFile(args.zip, "x") as archive:
            for name, data in files.items():
                entry = zipfile.ZipInfo("Spud/" + name)
                archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED)
        print("SHA-256", hashlib.sha256(args.zip.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
