"""Small historical summaries from public exports only. No model, device or profile access."""
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median

from repomap import ROOT


def public(path):
    if path.is_symlink() or not path.resolve().is_relative_to(ROOT / 'docs/results'):
        raise ValueError('Result path outside repository')
    return path.read_text(encoding='utf-8-sig')


def rows(path):
    return list(csv.DictReader(io.StringIO(public(path))))


def identity(folder):
    # A matching commit does not identify dirty builds. Look at recorded
    # inference inputs, while never claiming the installed binary is current.
    file = folder / 'validation.json'
    if not file.is_file():
        return 'no source fingerprint'
    inputs = json.loads(public(file)).get('source', {})
    count = 0
    for key, expected in inputs.items():
        if not key.startswith(('crates/', 'build/')):
            continue
        p = ROOT / key
        if not p.resolve().is_relative_to(ROOT) or p.is_symlink() or not p.is_file():
            return 'source changed'
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            return 'source changed'
        count += 1
    return f'{count} recorded source files match' if count else 'no source fingerprint'


def paired(folder):
    plans = json.loads(public(folder / 'model-plans.json'))
    metrics = rows(folder / 'model-pairs.csv')
    for case, plan in plans.items():
        sha = plan['exe']['B']
        if not re.fullmatch('[a-f0-9]{64}', sha) or not math.isfinite(plan['end']):
            raise ValueError('Missing binary SHA-256')
        for task in plan['tasks']:
            series = [r for r in metrics if r['model'] == case and r['task'] == task
                      and r['valid'] == 'True']
            keys = [int(r['pair']) for r in series]
            if len(set(keys)) != len(keys) or any(i < 1 for i in keys):
                raise ValueError('Duplicate pair')
            if len(series) < 3:
                continue
            if any(r['order'] != ('AB' if i % 2 else 'BA') for i, r in zip(keys, series)):
                raise ValueError('Pair order mismatch')
            rates = [[float(r[k+'_B']) for r in series] for k in ('prefill_tps', 'client_decode_tps')]
            if any(not math.isfinite(v) or v <= 0 for group in rates for v in group):
                raise ValueError('Invalid rate')
            yield dict(batch=case, task=task, model=plan['model'], mode=plan['mode'],
                       inputs=plan['inputs'][task]['length'], n=len(keys), end=plan['end'],
                       sha=sha, prefill=median(rates[0]), decode=median(rates[1]))


def latest():
    """Use the newest eligible complete export, not the highest throughput or mtime."""
    choices, notices = [], []
    for path in sorted((ROOT / 'docs/results').glob('*/model-plans.json')):
        try:
            items = list(paired(path.parent))
            if items:
                choices.append((max(r['end'] for r in items), path.parent, items))
        except (OSError, ValueError, KeyError, TypeError, csv.Error):
            notices.append(f'{path.parent.name}: incomplete evidence, skipped')
    if not choices:
        return notices + ['No compatible paired records']
    end, folder, items = max(choices)
    stamp = datetime.fromtimestamp(end, timezone.utc).date()
    prefix = folder.relative_to(ROOT).as_posix()
    result = notices + [f'{prefix}/model-pairs.csv · {stamp} UTC · {identity(folder)}',
                        'Historical short-probe arm B median tok/s; not a guarantee for the current binary. Repeat batches listed separately.']
    for r in items:
        result.append(f"{r['batch']} {r['model']} {r['mode']} {r['task']} in={r['inputs']} "
                      f"n={r['n']} prefill={r['prefill']:.2f} decode={r['decode']:.2f} "
                      f"exe={r['sha'][:12]}")
    return result


def snapshot(f):
    lines = ['# Spud working-tree snapshot', '', f"CLI {f['version']}, {len(f['formats'])} matrix formats.",
             'IDs below are GPU operator IDs. Counts show distinct linked operations recorded per model '
             'and do not establish commits, model acceptance or speed. Missing data is shown as N/A.']
    for path in sorted((ROOT / 'docs/results').glob('*/linked.csv')):
        data = rows(path)
        if not data or not {'model', 'format', 'operation', 'symbol'} <= data[0].keys():
            continue
        models = sorted({r['model'] for r in data})
        lines.extend(['', path.relative_to(ROOT).as_posix(), '',
                      '| GPU ID | Format | ' + ' | '.join(models) + ' |',
                      '|---|---|' + '---|' * len(models)])
        for i, name in enumerate(f['formats']):
            counts = [len({r['operation'] for r in data if r['format'] == name
                           and r['model'] == m and r['symbol']}) for m in models]
            lines.append(f'| {i} | {name} | ' + ' | '.join(str(n or 'N/A') for n in counts) + ' |')
    if not any(line.startswith('| GPU ID') for line in lines):
        lines.extend(['', 'No compatible linked records.', ', '.join(f['formats'])])
    lines.extend(['', '## Latest historical measurements with sufficient pairs', ''])
    return '\n'.join(lines + ['* '+row for row in latest()])
