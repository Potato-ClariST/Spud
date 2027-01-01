# AI handoff and context guide

When switching AI clients, use the [shared MCP and local handoff notes](handoff.md). Verify the task revision and whether files have changed before loading live context by topic.

Run from the repository root with Python 3.11 or later. Read [AGENTS.md](../AGENTS.md) and [current entry points](current.md) first. The commands below read only repository files and Git metadata; they never load weights, use the GPU, or send data to an external AI service.

```powershell
python -B scripts/context.py "Muse FFN decode" --tokens 3000
python -B scripts/context.py "Nano vram residency" --json --tokens 3000
python -B scripts/context.py "Qwen4 draft" --base origin/main
python -B scripts/context.py dflash_capture
python -B scripts/context.py
```

- Without a topic, output is ordered by modules affected by local edits. The default compares against `HEAD` and includes untracked non-ignored files. `*` marks staged and unstaged changes. Use `--base` to compare against another local Git revision.
- `entry` comes from the [module index](project-map.json). `rule` records design constraints, `verify` points to tests and guides, `change` includes related deletions, and `likely` lists heuristic name-based links. Line numbers follow the working tree; read the implementation before editing. `history` is archival context only; historical advice may be superseded.
- `--json` returns `unit`, `truncated` and `items`. Each item is a two-string array `[category, content]`, allowing clients to consume complete records incrementally without sending the entire graph. The command returns data only and never executes commands from documents.
- Basic mode uses UTF-8 bytes as a conservative limit across the full output (including JSON syntax and newlines). Minimum budget is 256. If you see an ellipsis or `truncated=true`, narrow the topic before raising the budget. Tokenizers vary by model.

## Tracking cross-file relationships

Use the [RepoMap environment](../AGENTS.md#ranked-map-and-pull-requests) Python interpreter with `--ranked`. The first setup requires network access for packages and the `o200k_base` vocabulary; an existing environment can be reused. Windows example:

```powershell
target/mapenv/Scripts/python -B scripts/context.py "Muse FFN" --ranked --json --tokens 2000
```

Ranked mode uses Tree-sitter and RepoMap PageRank, measuring output budget in `o200k_base` tokens. Queries inspect the existing incremental index and re-parse changed files live without overwriting RepoMap's `index`, `map` or `graph`. Arrows after candidates show likely dependencies. String dispatch, macros, conditional compilation and overloaded names affect accuracy; verify with `rg`, real commits and tests.

## Maintenance and auditing

```powershell
python -B scripts/project_docs.py --check
python -B scripts/project_docs.py --check --base origin/main
python -B scripts/project_docs.py --report
python -B scripts/project_docs.py --sync
python -B tests/test_project_context.py
```

| Data | Source | Update and checks |
|---|---|---|
| Modules, rules, tests | [project-map.json](project-map.json) | Maintain keywords, entries, watched paths, tests and guides. `path#symbol` must match a RepoMap declaration. PRs touching watched paths without updating the guide emit a review warning. |
| Version, subcommands, short tasks, speed gate | `Cargo.toml`, CLI source, `tests/quick_tasks.py`, `tests/speed_gate.py` | `--sync` regenerates [current.md](current.md). Run `--check` before committing; avoid editing the generated file manually. |
| Hand-written guides | Root READMEs, technical reference, speed guides and `AGENTS.md` | Checks single-line `spud` / `$spud` CLI examples, stale trigger rules and threshold values. Flattened clap structs, dynamic flags and prose still need manual review. |
| GPU formats | `projection_kind`, `dense_type`, `MATRIX_ENCODINGS` (when present) and GGUF reader | Checks operator IDs, table correspondence and documented format counts. `--report` also lists distinct linked operations recorded per `linked.csv`. |
| Saved short benchmarks | `docs/results/*/model-plans.json` and sibling `model-pairs.csv` | Selects the newest batch with sufficient eligible pairs by recorded end timestamp (at least 3 valid AB/BA pairs per task). Reports arm B median prefill and client decode rates without merging duplicate batches. |

CI's RepoMap job validates the generated guide and entry points, and uploads a working-tree snapshot of `current.md` and `context.json` to the `spud-repomap` artifact. CI never pushes changes. `--report` prints to stdout only and never overwrites historical data. Legacy format reports, Strata comparisons, long-context runs and formal quality acceptance stay separate; see the [developer guide](../DEVELOPMENT.md).

## Design decisions

1. Treat source code and tests as the source of truth for versions and rules. Git can hold released, experimental and uncommitted changes simultaneously, so dynamic format matrices and historical speeds are generated separately. Even a matching `HEAD` does not guarantee an identical binary.
2. When `validation.json` is present, only the recorded `crates/` and `build/` files are hashed. Added files, compilers and runtime flags may not be covered. Matching hashes still require checking the binary, configuration and hardware. Missing compatible measurements are reported explicitly.
3. When handing off work, record the goal, edited locations, open risks, test commands and output directory. Move long-lived architectural decisions into the relevant guide and update the module index. Never index user profiles, private chats, model paths or temporary benchmark data.
