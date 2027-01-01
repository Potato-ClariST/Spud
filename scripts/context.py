"""Build a bounded task handoff from live RepoMap data. No model or accelerator required."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import project_docs as docs
import repomap

ROOT = repomap.ROOT


def topics(query, specs, changed):
    q = query.casefold()
    words = set(re.findall(r'[a-z0-9_-]+', q))
    words.update(re.findall(r'[a-z0-9]+', q))
    hits = {}
    for key, spec in specs.items():
        terms = spec['terms'].split()
        matches = [t for t in terms if (t in words if t.isascii() else t in q)]
        score = len(matches) * 10 + (key in words)
        if not q:
            score = len(docs.affected(spec, changed))
        if score:
            hits[key] = score
    return sorted(hits, key=lambda k: -hits[k])[:5]


def locations(entry):
    name, _, symbol = entry.partition('#')
    if not symbol:
        return name
    return f'{name}:{dict(repomap.declarations(name, docs.read(name)))[symbol]} {symbol}'


def candidates(query, selected, changed, ranked):
    terms = set(re.findall(r'[a-z][a-z0-9_]+', query.lower()))
    terms -= {'the', 'and', 'for', 'optimize', 'fix', 'add', 'support', 'test', 'spud'}
    paths = {p.partition('#')[0] for spec in selected for p in spec['entry']}
    watch = tuple(w for spec in selected for w in spec['watch'])
    if ranked:
        import repomap_rank as rm
        entries = rm.index(persist=False)
        edges = rm.graph(entries)
        focus = paths | {p for p, (_, defs, _) in entries.items()
                         if any(n.lower() in terms for n, _ in defs)}
        if not query:
            focus.update(changed)
        order = rm.rank(edges, focus.intersection(entries))
    else:
        order = list(repomap.sources())
    hits = []
    for pos, name in enumerate(order):
        if name in paths or name.endswith('/project_docs.py'):
            continue
        lower = name.lower()
        score = 8 * name.startswith(watch) + sum(4 for t in terms if t in lower)
        if not query and name in changed:
            score += 10
        if ranked:
            defs = entries[name][1]
            score += max(0, 6 - pos // 4)
        else:
            text = (ROOT / name).read_text(encoding='utf-8-sig', errors='replace')
            if not score and not any(t in text.lower() for t in terms):
                continue
            defs = list(repomap.declarations(name, text))
        matches = [(n, i) for n, i in defs if any(t in n.lower() for t in terms)]
        score += min(len(matches), 3) + 24 * any(n.lower() in terms - {'decode', 'model', 'test'}
                                                 for n, _ in matches)
        if score:
            hits.append((-score, pos, name, (matches or defs)[:3]))
    for _, _, name, syms in sorted(hits)[:14]:
        text = ('* ' if name in changed else '') + name + ' ' + ' '.join(
            f'{n}@{i}' for n, i in syms)
        if ranked and edges[name]:
            text += ' -> ' + edges[name].most_common(1)[0][0]
        yield text


def blocks(query, base, ranked):
    specs, facts = docs.modules(), docs.facts()
    changed = repomap.changes(base)
    head = repomap.git('rev-parse', '--short=12', 'HEAD').strip()
    branch = repomap.git('branch', '--show-current').strip()
    yield 'repo', f'Spud {facts["version"]} {branch or "detached"}@{head} | * vs {base} ({len(changed)})'
    keys = topics(query, specs, changed)
    selected = [specs[k] for k in keys]
    yield 'read', 'AGENTS.md · docs/current.md · DEVELOPMENT.md'
    yield 'guard', (f"Speed gate {facts['threshold']}%, holdout >{facts['long_min']} tokens. "
                    "Preserve uncommitted changes and profiles. Speed does not imply quality approval.")
    if docs.generate(specs, facts) != docs.read(docs.CURRENT):
        yield 'warning', 'docs/current.md is out of sync; verify against source.'
    for key, spec in zip(keys, selected):
        first = spec['entry'][0]
        marker = '*' if first.partition('#')[0] in changed else ''
        yield 'entry', f'{key} {marker}{locations(first)}'
    if '_' in query and query.isidentifier():
        for name in repomap.sources():
            source = (ROOT / name).read_text(encoding='utf-8-sig', errors='replace')
            if query in source:
                for symbol, number in repomap.declarations(name, source):
                    if symbol == query:
                        yield 'symbol', f'{name}:{number} {symbol}'
                        break
    if not keys:
        yield 'topics', ' '.join(specs)
    for spec in selected:
        yield 'rule', spec['name']+' · '+spec['rule']
        yield 'verify', spec['test']+' · '+spec['guide']
    seen = {spec['entry'][0] for spec in selected}
    for spec in selected:
        for entry in spec['entry'][1:]:
            if entry in seen:
                continue
            seen.add(entry)
            marker = '*' if entry.partition('#')[0] in changed else ''
            yield 'entry', marker+locations(entry)
    if set(keys) & {'decode', 'bench', 'ffn', 'norm', 'attention', 'wmma', 'memory'}:
        yield 'gate', 'tests/bench_long_tasks.py --gate · tests/bench_long_holdout.py · docs/benchmarks.md'
    if set(keys) & {'format', 'ffn', 'wmma'}:
        yield 'formats', f"{len(facts['formats'])} · " + ' '.join(facts['formats'])
    if set(keys) & {'draft', 'wmma', 'bench'}:
        yield 'history', ('Prior FP8 verify candidate missed balanced thresholds; do not apply to other candidates. '
                          'docs/benchmarks.md')
    if 'bench' in keys:
        yield 'history', 'See docs/benchmarks.md for timing definitions.'
    if set(keys) & {'muse', 'nano', 'qwen4', 'bench'}:
        from project_evidence import latest
        models = {'muse': 'muse ', 'nano': 'nano ', 'qwen4': 'iq3 '}
        wanted = tuple(models[k] for k in keys if k in models)
        for row in latest():
            if 'exe=' not in row or not wanted or row.startswith(wanted):
                yield 'history', row
    for p in sorted({p for spec in selected for p in docs.affected(spec, changed)})[:8]:
        yield 'change', p if (ROOT / p).is_file() else p+' (removed)'
    for hit in candidates(query, selected, changed, ranked):
        yield 'likely', hit.rstrip()


def render(rows, budget, as_json=False, encoder=None):
    # Count the whole serialized value including newline and truncation marker.
    def pack(items, cut):
        unit = 'o200k_base' if encoder else 'utf8_bytes'
        if as_json:
            return json.dumps(dict(unit=unit, truncated=cut, items=items), ensure_ascii=False,
                              separators=(',', ':')) + '\n'
        return ('['+unit+']\n'+''.join(f'{k}: {v}\n' for k, v in items)
                + ('…\n' if cut else ''))

    def size(s):
        return len(encoder.encode_ordinary(s)) if encoder else len(s.encode())

    items = []
    for row in rows:
        trial = items + [row]
        if max(size(pack(trial, cut)) for cut in (True, False)) > budget:
            return pack(items, True)
        items = trial
    return pack(items, False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('query', nargs='*')
    p.add_argument('--tokens', type=int, default=3000,
                   help='o200k with --ranked, otherwise conservative UTF-8 byte limit')
    p.add_argument('--base', default='HEAD')
    p.add_argument('--json', action='store_true')
    p.add_argument('--ranked', action='store_true', help='use the installed RepoMap environment')
    args = p.parse_args()
    if args.tokens < 256:
        p.error('minimum budget is 256')
    encoder = None
    if args.ranked:
        try:
            import repomap_rank
        except ImportError:
            p.error('use the RepoMap environment or omit --ranked')
        encoder = repomap_rank.tiktoken.get_encoding('o200k_base')
    print(render(blocks(' '.join(args.query), args.base, args.ranked),
                 args.tokens, args.json, encoder), end='')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', newline='\n')
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
