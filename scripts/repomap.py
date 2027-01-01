"""Print a compact working-tree map or find symbols and likely references."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUST = re.compile(
    r'^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+|unsafe\s+|const\s+|extern "C"\s+)*'
    r'(fn|struct|enum|trait|type|mod|union|macro_rules!|const|static)\s+(\w+)'
)
NATIVE = re.compile(
    r'^(?!\s*(?:return|if|while|for|switch)\b)\s*(?:[\w:<>]+\s+|extern "C"\s+)+'
    r'[*&]?([a-zA-Z_]\w*)\s*\('
)
OTHER = {
    '.py': re.compile(r'^\s*(?:async )?(class|def)\s+(\w+)'),
    '.ps1': re.compile(r'^\s*(function)\s+([\w-]+)', re.I),
    '.cs': re.compile(r'^\s*(?:public |private |internal |static |sealed |partial )*(class|struct|enum|interface|record)\s+(\w+)'),
}
EXTENSIONS = {'.rs', '.hip', '.cpp', '.hpp', '.h', '.cuh', *OTHER}


def git(*args):
    # The MCP reader owns stdin. Inheriting its open pipe can stall Git on Windows.
    return subprocess.check_output(['git', '--no-optional-locks', *args], cwd=ROOT,
                                   stdin=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                   timeout=30).decode()


def sources():
    raw = git('ls-files', '-z', '--cached', '--others', '--exclude-standard',
              '--', 'crates', 'tools', 'tests', 'scripts')
    for name in sorted(set(raw.split('\0'))):
        path = ROOT / name
        if path.suffix in EXTENSIONS and path.is_file() and not path.is_symlink():
            yield name


def changes(base='HEAD'):
    """Include staged, unstaged, removed and non-ignored new paths. No index refresh."""
    def names(*args):
        return set(git(*args).split('\0')) - {''}

    rev = git('rev-parse', '--verify', '--end-of-options', base + '^{commit}').strip()
    return (names('diff', '--no-ext-diff', '--name-only', '--no-renames', '-z', rev, '--')
            | names('ls-files', '-z', '--others', '--exclude-standard'))


def declarations(path, text):
    """One-based lines, using the same heuristic as literal map queries."""
    ext = Path(path).suffix
    for i, line in enumerate(text.splitlines(), 1):
        if item := symbol(ext, line):
            yield item[1], i


def overview(files):
    groups = defaultdict(list)
    for name in files:
        parts = name.split('/')
        if name.startswith('crates/spud/src/'):
            key = 'crates/spud/src/' + Path(parts[3]).stem
        elif name.startswith('crates/spud/') and not name.endswith('.rs'):
            key = 'crates/spud (native)'
        else:
            key = '/'.join(parts[:2]) if parts[0] in ('tools', 'crates') else parts[0]
        groups[key].append(name)
    yield f'{len(files)} source files | group, count, entry files or children'
    for key, names in sorted(groups.items()):
        entries = [n for n in names if n.endswith(('/main.rs', '/lib.rs'))
                   or n in (key + '.rs', key + '/mod.rs')]
        if entries:
            detail = ', '.join(entries)
        else:
            detail = ', '.join(Path(n).name for n in names[:5])
        yield f'{key} ({len(names)})  {detail}'
        if len(names) > 10 and key.startswith('crates/spud/src/'):
            children = sorted({Path(n[len(key)+1:].split('/')[0]).stem
                               for n in names if n.startswith(key + '/')})
            yield '    ' + ' '.join(children)


def symbol(ext, line):
    if ext == '.rs' or ext in OTHER:
        match = OTHER.get(ext, RUST).match(line)
        if match:
            return match.groups()
    elif match := NATIVE.match(line):
        return ('kernel' if 'KERNEL' in line or '__global__' in line else 'fn', match[1])
    return None


def search(files, terms):
    ranked = []
    for name in files:
        ext = Path(name).suffix
        path = name.lower()
        defs, refs = [], []
        found = {t for t in terms if t in path}
        lines = (ROOT / name).read_text(encoding='utf-8-sig', errors='replace').splitlines()
        for number, line in enumerate(lines, 1):
            lower = line.lower()
            hits = {t for t in terms if t in lower}
            found.update(hits)
            item = symbol(ext, line)
            if item:
                kind, ident = item
                score = sum(10 if t == ident.lower() else 4 if t in ident.lower() else 0
                            for t in terms)
                if kind == 'mod' and score:
                    score = 2
                defs.append((-score, number, f'{number} {kind} {ident}'))
                if score:
                    continue
            if hits and not lower.lstrip().startswith(('//', '#[')):
                refs.append(f'{number} ~ {line.strip()[:100]}')
        if len(found) != len(terms):
            continue
        defs.sort()
        matched = [s for weight, _, s in defs if weight]
        score = sum(12 if t == Path(path).stem else 2 if t in path else 0 for t in terms)
        score += (-defs[0][0] if defs else 0) + min(3, len(matched)) + min(2, len(refs))
        rows = matched[:6] + refs[:2]
        if not matched and any(t in path for t in terms):
            rows = [s for _, _, s in defs[:5]] + rows
        ranked.append((-score, name, rows))
    if not ranked:
        yield 'No matching source files.'
    for _, name, rows in sorted(ranked):
        yield name
        for row in rows:
            yield '  ' + row


def main():
    sys.stdout.reconfigure(errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('terms', nargs='*', help='literal substrings, all required per file')
    parser.add_argument('--scope', default='', help='repository-relative path prefix')
    parser.add_argument('--chars', type=int, default=5000, help='output character budget')
    args = parser.parse_args()
    if args.chars < 100:
        parser.error('--chars must be at least 100')
    files = [n for n in sources() if n.startswith(args.scope.replace(chr(92), '/'))]
    rows = search(files, set(t.lower() for t in args.terms)) if args.terms else overview(files)
    left = args.chars
    for row in rows:
        if len(row) + 1 > left - 36:
            print('... narrow scope or raise --chars')
            break
        print(row)
        left -= len(row) + 1


if __name__ == '__main__':
    main()
