# Building Spud

For normal use, follow the [desktop guide](README.md). For development, start with the [architecture](docs/architecture.md) and [source map](docs/current.md).

## CPU checks

Use stable Rust with rustfmt and Clippy, Python 3.12 and Git. Run these checks from the repository root.

```powershell
cargo fmt --all --check
cargo clippy --workspace --exclude spud-hip-smoke --locked --all-targets -- -D warnings
cargo test --workspace --exclude spud-hip-smoke --locked
python -B scripts/rust_notices.py --check
python -B scripts/project_docs.py --check
python -B scripts/review_source.py --public
```

The [CI workflow](.github/workflows/ci.yml) also runs Python, repository map and browser tests. See [benchmark methodology](docs/benchmarks.md) for GPU performance changes.

## Publish a Windows release

Run [Windows release](.github/workflows/release.yml) manually on `main` after updating the version and changelog. GitHub builds the ZIP and MSI, verifies both against the commit, then attaches them and their checksums to an unpublished draft.

Wait for CI, GUI and HIP checks on the same commit. Download all five draft assets to one folder on a gfx1201 machine. Set `$zip` and `$msi` to the downloaded paths and `$revision` to the full tested commit. Run both package checks below. Start a fresh profile, test GGUF and Spud v2 chat and check the release notes for hardware limits and untested scenarios. Publish the verified draft without replacing its files.

## Reproduce the Windows build locally

Use PowerShell 7 in a Windows x64 MSVC developer environment. Install the Windows SDK, .NET Framework 4.8, stable MSVC Rust with local library documentation, a Windows ROCm SDK with HIP and LLVM tools, and 64-bit CPython 3.12 for `msilib`. Set `ROCM_PATH` and `HIP_PATH` to the SDK root. Use `HIP_DEVICE_LIB_PATH` for the AMD bitcode directory. Build from a clean checkout. Each package records the source commit.

```powershell
$revision = git rev-parse HEAD
$zip, $msi = .\scripts\Build-SpudPortable.ps1 -Installer
.\tests\Test-SpudPortable.ps1 -Archive $zip -ExpectedCommit $revision -Hardware
.\tests\Test-SpudInstaller.ps1 -Package $msi -ExpectedCommit $revision
.\tools\spud-gui\tests\Test-Download.ps1
.\tools\spud-gui\tests\Test-Transport.ps1 -Portable
.\tools\spud-gui\tests\Test-Desktop.ps1 -Portable
```

The hardware check requires a gfx1201 GPU and compatible driver. The MSI check resolves installation paths and verifies the embedded files without installing them. For a release, exercise first load, a chat request, stop and restart on the extracted build. Record any remaining gaps in the release notes.
