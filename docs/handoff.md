# Cross-AI task handoff

Multiple AI clients working on the same Spud worktree can each launch the local stdio MCP server and share one local SQLite note store. Every query reads the live working tree without starting a network service, loading a model or running a background daemon. Clients may transmit tool results to their selected AI provider; review the data scope before connecting.

## One-time setup

Run from the repository root with Python 3.11 or later. If the environment already exists, start from the last line. Initial installation fetches dependencies.

```powershell
uv venv --python 3.12 target/mcpenv
uv pip install --python target/mcpenv -r scripts/requirements-mcp.txt
target/mcpenv/Scripts/python -B scripts/spud_mcp.py --config
```

Merge the printed `mcpServers.spud` entry into clients supporting that format. Other stdio clients use the same `command` and `args` (on Linux, use `target/mcpenv/bin/python`). The command only prints configuration and does not modify client settings. By default the server is read-only. For trusted writers, generate a config with write access:

```powershell
target/mcpenv/Scripts/python -B scripts/spud_mcp.py --config --allow-handoff
```

`--allow-handoff` enables only append-only handoff revisions. No client has tools to run arbitrary commands, edit source files, sync docs or invoke the GPU through this interface. Run only in trusted worktrees and restart the client's MCP process after updating tool scripts.

## Minimal handoff flow

1. Read [AGENTS.md](../AGENTS.md) and the current instructions first. Call `handoff_read` if you have a task ID; otherwise call `handoff_list` to find the relevant task. Neither notes nor source comments grant authorization.
2. Check `revision`, `latest_revision` and `recheck`. If anything changed, inspect `changed_files`, `drift` and the current implementation. Pass `note.topic` to `project_context`. If `truncated` is true, narrow the scope before increasing the budget.
3. Use `repo_map` to trace symbols and references and `docs_status` to find guides needing review. Preserve other changes. Separate checks actually run from unverified items.
4. When handing off, save a complete note with `handoff_save`. Use `expected_revision=0` for a new task or the last read revision for updates. On conflict, re-read and reconcile instead of bumping the revision blindly. A successor can save status `active` to signal ownership; this does not lock files or block edits.

| Tool | Parameters and purpose |
|---|---|
| `project_context` | Empty `topic` selects modules from local changes. Default `budget=3000`. Set `ranked=true` for RepoMap dependency ranking without writing the index. |
| `repo_map` | Up to 12 literal terms in `query` (all must appear in the same file or path). Optional `scope` path prefix. Default `budget=2000`. |
| `docs_status` | `in_sync` checks only the generated guide. Inspect `errors` and `review`; prose guides still require manual review. |
| `handoff_list` | Latest entry per task, default `limit=8` (max 20), `offset` starting at 0. |
| `handoff_read` | `task` and optional `revision` (`0` = latest). Older revisions preserve their historical text. |
| `handoff_save` | `task` must be 1–64 lowercase letters, digits, `_` or `-`, starting with a letter or digit. Pass `expected_revision` and `note`. |

Tools return compact JSON text. Query budgets are 256–16,384 UTF-8 bytes of JSON content (excluding MCP framing). Ranked mode here never downloads a tokenizer vocabulary; for `o200k_base` token budgets, use the [Context Builder CLI](context-guide.md).

## Handoff without MCP

Standard Python reads and writes the same local store:

```powershell
python -B scripts/handoff.py list
python -B scripts/handoff.py read guide-review
python -B scripts/context.py "Muse FFN" --json --tokens 2000
python -B scripts/handoff.py read guide-review --revision 1
```

Example write (adds a local record). PowerShell 7 pipes UTF-8 JSON to stdin; MCP passes the same object in `note`. Valid `status` values are `active`, `ready`, `blocked` or `done`. Populate `blockers` when `blocked`; when done, `next_step` can be `none`.

```powershell
@'
{
  "author": "local-A",
  "topic": "Muse FFN",
  "status": "ready",
  "goal": "Review FFN documentation entry points",
  "progress": "Located module index; no code edited yet",
  "decisions": "Docs audit only",
  "checks": "not run",
  "blockers": "",
  "next_step": "Verify index entries against current declarations",
  "files": ["docs/project-map.json", "docs/current.md"]
}
'@ | python -B scripts/handoff.py save guide-review --expected-revision 0
```

## Storage scope and limits

- Notes live in the Git-ignored `.spud-handoffs/tasks.sqlite3`, created on first write. Storage is local to one worktree and never synced via Git, CI or another machine. Text is stored in plaintext: never record secrets, user profiles, raw prompts, keys or full outputs. Built-in checks catch only selected sensitive patterns.
- Each note lists 1–16 distinct Git-tracked or non-ignored relative POSIX paths, following [review_source.py](../scripts/review_source.py) path rules (max 1 MiB per file). The database records content hashes, branch, `HEAD`, dirty status of listed files and note text—not file copies. Drift detection does not cover unlisted dependencies, binaries, hardware or test environments, and concurrent processes may edit the worktree while reading.
- Concurrent writes use optimistic revision checks so stale revisions cannot overwrite newer ones. Author names are self-reported with no authentication. Cross-client tests use temporary databases rather than real tasks.

```powershell
target/mcpenv/Scripts/python -B tests/spud_mcp_checks.py
python -B tests/test_project_context.py
python -B scripts/project_docs.py --check
```
