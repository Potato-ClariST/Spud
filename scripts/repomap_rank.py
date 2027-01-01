"""Rank likely file dependencies for a PR or a local topic."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import tiktoken
from tree_sitter import Language, Parser
import tree_sitter_cpp
import tree_sitter_rust

from repomap import ROOT, OTHER, sources, symbol

OUT = ROOT / 'target' / 'repomap'
os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(OUT / 'tokenizer'))
RUST = Parser(Language(tree_sitter_rust.language()))
CPP = Parser(Language(tree_sitter_cpp.language()))
ITEMS = {'function_item', 'struct_item', 'enum_item', 'trait_item', 'const_item',
         'type_item', 'static_item', 'macro_definition', 'class_specifier', 'struct_specifier'}


def parse(ext, data):
    defs, refs = [], set()
    if ext in OTHER:
        for i, line in enumerate(data.decode('utf8', 'replace').splitlines(), 1):
            if item := symbol(ext, line):
                defs.append((item[1], i))
            refs.update(re.findall(r'\b\w+\b', line))
    else:
        if ext != '.rs':
            data = re.sub(rb'\b(?:KERNEL|__global__|__device__|__forceinline__|__host__)\b', b' ', data)
        stack = [(RUST if ext == '.rs' else CPP).parse(data).root_node]
        while stack:
            node = stack.pop()
            stack.extend(reversed(node.named_children))
            if node.type in ITEMS:
                name = node.child_by_field_name('name')
            elif node.type == 'function_definition':
                name = node.child_by_field_name('declarator')
                while name and name.type in ('function_declarator', 'pointer_declarator', 'reference_declarator'):
                    name = name.child_by_field_name('declarator')
            else:
                if node.type in ('identifier', 'field_identifier', 'type_identifier', 'string_content'):
                    if re.fullmatch(rb'\w+', node.text):
                        refs.add(node.text.decode())
                continue
            if name:
                defs.append((name.text.decode('utf8', 'replace'), name.start_point.row + 1))
    return defs, sorted(refs.difference(n for n, _ in defs))


def index(*, persist=True):
    cache = OUT / 'index.json'
    try:
        old = json.loads(cache.read_text('utf8'))
    except (OSError, ValueError):
        old = {}
    version = Path(__file__).read_bytes() + (ROOT / 'scripts/repomap.py').read_bytes()
    version += (ROOT / 'scripts/requirements-repomap.txt').read_bytes()
    entries = {}
    for path in sources():
        data = (ROOT / path).read_bytes()
        key = hashlib.sha256(version + data).hexdigest()
        if path in old and old[path][0] == key:
            entries[path] = old[path]
        else:
            entries[path] = [key, *parse(Path(path).suffix, data)]
    if not persist:
        return entries
    temp = cache.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(entries), encoding='utf8')
    temp.replace(cache)
    return entries


def graph(entries):
    def family(path):
        ext = Path(path).suffix
        return ext if ext in OTHER or ext == '.rs' else 'native'

    owners = defaultdict(set)
    for path, (_, defs, _) in entries.items():
        for name, _ in defs:
            owners[name].add(path)
    edges = {p: Counter() for p in entries}
    families = {p: family(p) for p in entries}
    for path, (_, _, refs) in entries.items():
        for name in refs:
            targets = owners.get(name)
            if targets and len(targets) <= 3 and len(name) >= 4:
                for target in sorted(targets):
                    if families[path] != families[target] and not (
                        families[path] == '.rs' and families[target] == 'native' and '_' in name
                    ):
                        continue
                    edges[path][target] += 1 / len(targets)
    return edges


def rank(edges, focus):
    # Follow references and give callers a smaller reverse weight.
    links = {p: row.copy() for p, row in edges.items()}
    for p, row in edges.items():
        for q, weight in row.items():
            links[q][p] += weight * 0.35
    seed = focus or set(edges)
    base = {p: float(p in seed) / len(seed) for p in edges}
    scores = base
    for _ in range(24):
        missing = sum(scores[p] for p in links if not links[p])
        nxt = {p: (0.15 + 0.85 * missing) * v for p, v in base.items()}
        for p, row in links.items():
            total = sum(row.values())
            for q, w in row.items():
                nxt[q] += 0.85 * scores[p] * w / total
        scores = nxt
    return sorted(scores, key=lambda p: (p not in focus, -scores[p], p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', help='Git revision to compare against the working tree')
    parser.add_argument('--tokens', type=int, default=3000)
    parser.add_argument('topic', nargs='?', default='')
    args = parser.parse_args()
    if args.tokens < 128:
        parser.error('minimum budget is 128 tokens')
    OUT.mkdir(parents=True, exist_ok=True)
    entries = index()
    edges = graph(entries)
    changed = set()
    if args.base:
        diff = subprocess.check_output(['git', 'diff', '--name-only', '-z', args.base, '--'], cwd=ROOT)
        changed = set(diff.decode().split('\0')) - {''}
    topic = args.topic.lower()
    focus = changed.intersection(entries)
    if topic:
        focus.update(p for p, (_, defs, refs) in entries.items()
                     if topic in p.lower() or topic in refs or any(topic in n.lower() for n, _ in defs))
    order = rank(edges, focus)
    enc = tiktoken.get_encoding('o200k_base')
    report = (f'Spud RepoMap | {len(entries)} files | {len(changed)} changed | '
              f'{len(focus)} indexed focus files (*), otherwise global ranking\n'
              'Symbols @ line | -> likely dependencies by name\n')
    for p in order:
        defs = sorted(entries[p][1], key=lambda d: topic not in d[0].lower())
        block = ('* ' if p in focus else '  ') + p + '\n'
        if defs:
            block += '    ' + ' '.join(f'{n}@{i}' for n, i in defs[:7]) + '\n'
        for q, _ in edges[p].most_common(2):
            block += f'    -> {q}\n'
        if len(enc.encode_ordinary(report + block)) > args.tokens:
            break
        report += block
    (OUT / 'map.txt').write_bytes(report.encode())
    (OUT / 'graph.json').write_text(json.dumps(dict(changed=sorted(changed), order=order,
        definitions={p: v[1] for p, v in entries.items()}, edges=edges), indent=2), encoding='utf8')
    print(report, end='')


if __name__ == '__main__':
    main()
