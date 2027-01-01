"""Local versioned task notes shared by the CLI and MCP. No model SDK needed."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import re
import sqlite3
import subprocess
import sys

import repomap
from repomap import git
from review_source import check_file, SENSITIVE

ROOT = repomap.ROOT
DATABASE = ROOT / '.spud-handoffs' / 'tasks.sqlite3'
STATES = ('active', 'ready', 'blocked', 'done')
LIMITS = dict(author=64, topic=160, goal=400, progress=700, checks=700, next_step=500,
              decisions=500, blockers=400)


def task_id(task):
    if not isinstance(task, str) or not re.fullmatch('[a-z0-9][a-z0-9_-]{0,63}', task):
        raise ValueError('Use a short lowercase task ID with letters, digits, - or _')
    return task


def validate(note):
    if not isinstance(note, dict) or set(note) - {*LIMITS, 'files', 'status'}:
        raise ValueError('Unexpected handoff fields')
    if note.get('status') not in STATES:
        raise ValueError('Expected active, ready, blocked or done')
    for key, limit in LIMITS.items():
        value = note.get(key, '')
        if (not isinstance(value, str) or len(value) > limit or '\0' in value or
                (not value.strip() and key not in ('blockers', 'decisions'))):
            raise ValueError(f'Invalid or missing {key} (max {limit} characters)')
    if note['status'] == 'blocked' and not note.get('blockers', '').strip():
        raise ValueError('Describe the blocker')
    files = note.get('files')
    if (not isinstance(files, list) or not 1 <= len(files) <= 16
            or any(not isinstance(f, str) or len(f) > 256 for f in files)
            or len(set(files)) != len(files)):
        raise ValueError('Specify 1 to 16 distinct repository files')
    if SENSITIVE.search(json.dumps(note, ensure_ascii=False).encode()):
        raise ValueError('Remove possible private paths or credentials')


def snapshot(files, *, saving=False):
    names = set(git('ls-files', '-z', '--cached', '--others', '--exclude-standard').split('\0'))
    hashes = {}
    for name in files:
        check_file(name, b'')
        path = ROOT / name
        if name not in names:
            if saving:
                raise ValueError('File is ignored or unknown to Git')
            hashes[name] = 'absent'
        elif path.resolve() != path or path.is_symlink():
            if saving:
                raise ValueError('Linked files are not supported')
            hashes[name] = 'linked'
        elif not path.is_file():
            hashes[name] = 'deleted'
        elif path.stat().st_size > 2**20:
            if saving:
                raise ValueError('Select source or small evidence files (max 1 MiB each)')
            hashes[name] = 'oversized'
        else:
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(head=git('rev-parse', 'HEAD').strip(),
                branch=git('branch', '--show-current').strip() or 'detached',
                dirty=sorted(set(files) & repomap.changes()), hashes=hashes)


def connect(db, write=False):
    if db.resolve() != db or db.is_symlink():
        raise ValueError('Linked storage is not supported')
    if write:
        db.parent.mkdir(mode=0o700, exist_ok=True)
        return sqlite3.connect(db, timeout=5)
    return sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)


def save(task, expected_revision, note, *, db=DATABASE):
    task_id(task)
    if type(expected_revision) is not int or not 0 <= expected_revision < 2**63 - 1:
        raise ValueError('Invalid expected_revision')
    validate(note)
    state = snapshot(note['files'], saving=True)
    with closing(connect(db, write=True)) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        conn.execute('''CREATE TABLE IF NOT EXISTS notes (
            task TEXT, revision INTEGER, saved TEXT, note TEXT, snapshot TEXT,
            PRIMARY KEY (task, revision))''')
        latest, = conn.execute('SELECT coalesce(max(revision),0) FROM notes WHERE task=?',
                               (task,)).fetchone()
        if latest != expected_revision:
            raise ValueError(f'Revision conflict, latest is {latest}. Read again and reconcile.')
        saved = datetime.now(timezone.utc).isoformat(timespec='seconds')
        conn.execute('INSERT INTO notes VALUES (?,?,?,?,?)',
                     (task, latest + 1, saved, json.dumps(note), json.dumps(state)))
    return dict(task=task, revision=latest + 1, saved=saved, head=state['head'])


def recent(limit=8, offset=0, *, db=DATABASE):
    if not 1 <= limit <= 20 or not 0 <= offset <= 2**31 - 1:
        raise ValueError('Expected limit 1..20 and a non-negative offset')
    if not db.exists():
        return []
    with closing(connect(db)) as conn:
        rows = conn.execute('''SELECT task, revision, saved, note FROM notes
            WHERE rowid IN (SELECT max(rowid) FROM notes GROUP BY task)
            ORDER BY rowid DESC LIMIT ? OFFSET ?''', (limit, offset))
        return [dict(task=t, revision=r, saved=s,
                     **{k: data[k] for k in ('topic', 'status', 'author')})
                for t, r, s, n in rows for data in [json.loads(n)]]


def read(task, revision=0, *, db=DATABASE):
    task_id(task)
    if type(revision) is not int or not 0 <= revision < 2**63:
        raise ValueError('Invalid revision')
    if not db.exists():
        raise ValueError('No local handoffs yet')
    with closing(connect(db)) as conn:
        row = conn.execute('''SELECT revision, saved, note, snapshot,
              (SELECT max(revision) FROM notes WHERE task=?) FROM notes
              WHERE task=? AND (?=0 OR revision=?) ORDER BY revision DESC LIMIT 1''',
                           (task, task, revision, revision)).fetchone()
    if not row:
        raise ValueError('Unknown task or revision')
    rev, saved, raw, previous, latest = row
    note, old = json.loads(raw), json.loads(previous)
    validate(note)
    now = snapshot(note['files'])
    changed = [name for name, digest in now['hashes'].items() if old['hashes'].get(name) != digest]
    drift = [k for k in ('head', 'branch', 'dirty') if old[k] != now[k]]
    return dict(task=task, revision=rev, latest_revision=latest, saved=saved, note=note,
                recheck=bool(changed or drift or rev != latest), changed_files=changed,
                drift=drift, before={k: old[k] for k in ('head', 'branch', 'dirty')},
                current={k: now[k] for k in ('head', 'branch', 'dirty')})


def main(*, db=DATABASE):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    listing = commands.add_parser('list')
    listing.add_argument('--limit', type=int, default=8)
    listing.add_argument('--offset', type=int, default=0)
    show = commands.add_parser('read')
    show.add_argument('task')
    show.add_argument('--revision', type=int, default=0)
    write = commands.add_parser('save', help='Read a UTF-8 JSON note on stdin')
    write.add_argument('task')
    write.add_argument('--expected-revision', type=int, required=True)
    args = parser.parse_args()
    if args.action == 'list':
        result = recent(args.limit, args.offset, db=db)
    elif args.action == 'read':
        result = read(args.task, args.revision, db=db)
    else:
        raw = sys.stdin.buffer.read(65537)
        if len(raw) > 65536:
            parser.error('Input exceeds 64 KiB')
        result = save(args.task, args.expected_revision, json.loads(raw), db=db)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    try:
        main()
    except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
