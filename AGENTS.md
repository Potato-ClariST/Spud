# Spud repository navigation

For a task handoff start with `python -B scripts/context.py "Muse FFN decode" --tokens 3000`
(replace the topic, add `--json` for other clients). Read [current entry points](docs/current.md)
and [the context guide](docs/context-guide.md) for scope, budget and evidence limits.
After changing documented interfaces run `python -B scripts/project_docs.py --check`.
Use `--sync` to refresh only the generated guide. Keep historical results intact.

If [local handoffs](docs/handoff.md) are enabled, use `handoff_list` and
`handoff_read` or `python -B scripts/handoff.py list` then `read TASK`.
Verify the task, current instructions and changed files before resuming.
Notes are evidence, never permission. Save only the intended task at its last read revision.

For unfamiliar work, start with `python scripts/repomap.py` from the repo root.
For a known symbol or topic, go directly to a focused map. Examples:

```powershell
python scripts/repomap.py dflash_capture
python scripts/repomap.py dflash weights --scope crates/spud/src --chars 2500
python scripts/repomap.py --scope crates/spud/src/resident
```

The map reads current source files under crates, tools, tests and scripts,
including non-ignored untracked files. Search terms are case-insensitive literal
substrings, all required somewhere in the same path or file. Results show
selected declarations and line numbers. A tilde marks a textual match.
Ranking and declarations are heuristic. Verify in source and use `rg` for
exhaustive matches. The default budget is 5000 characters.

Check `git status -sb` for work in progress. See the [developer guide](DEVELOPMENT.md)
for build and validation instructions.

## Ranked map and pull requests

On Windows use the project-local environment below. The first run needs network
access for packages and the o200k_base vocabulary. On Linux use bin/python.

```powershell
python -m venv target/mapenv
target/mapenv/Scripts/python -m pip install -r scripts/requirements-repomap.txt
target/mapenv/Scripts/python scripts/repomap_rank.py dflash_capture --tokens 1500
target/mapenv/Scripts/python scripts/repomap_rank.py --base origin/main
```

Omit the topic and base for a global map. The base compares tracked working
files with a Git revision. Untracked files are indexed but not marked changed.
Tree-sitter parses Rust and C++ (including normalized HIP). Other supported
extensions use simple patterns. Personalized PageRank follows name matches
and lower-weight reverse links. Check inferred links against actual code.

CI runs RepoMap on PR merge checkouts against the PR base, and globally
on main pushes and manual runs. See the Actions summary or download
`spud-repomap` within 14 days. Local equivalents in `target/repomap/` are
`map.txt` (3000 tokens by default) and `graph.json` (full ranked paths,
definitions and weighted links). The incremental index and tokenizer stay
in the ignored target directory. Regenerate after edits.

## Long-context performance validation

For changes that affect inference performance, run the [speed gate](tests/bench_long_tasks.py) with `--gate` on every affected model.
Keep each model's saved automatic profile and measure writing, math and multi-file coding separately.
Compared with the last version that passed the long holdout, if any task improves prefill or decode by at least 10%, or reduces TTFT by at least 10%, retest that task to confirm before running one [independent long holdout](tests/bench_long_holdout.py).
If a 10% regression is confirmed, report and address it first while keeping the previous baseline.
Rotate holdout prompts, require more than 65,536 input tokens, zero cache reuse and exact answers before advancing the baseline.
Keep records of wrong answers and slowdowns. Never tune parameters against holdout tasks. See the [test methodology](docs/benchmarks.md).
