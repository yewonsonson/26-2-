"""Validate source identity, documentation, episode coverage, and published summaries."""
import ast
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from urllib.parse import unquote

from build_results import expected_outputs

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def main():
    manifest = read('repository_manifest.json')
    for row in manifest['files']:
        path = ROOT / row['path']
        assert path.is_file(), f'Missing: {row["path"]}'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256'], f'Changed: {row["path"]}'
    sources = read('source_manifest.json')
    for row in sources['files']:
        if 'path' in row:
            assert hashlib.sha256((ROOT / row['path']).read_bytes()).hexdigest() == row['exported_sha256'], row['path']
    python_files = sorted(p for p in ROOT.rglob('*.py') if '.git' not in p.parts and '__pycache__' not in p.parts)
    for path in python_files:
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    authored_docs = [ROOT / 'README.md', ROOT / 'THIRD_PARTY_NOTICES.md', *sorted((ROOT / 'docs').glob('*.md'))]
    for path in authored_docs:
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', path.read_text(encoding='utf-8')):
            if '://' in target or target.startswith(('#', 'mailto:')):
                continue
            local = unquote(target.split('#')[0])
            assert (path.parent / local).exists(), f'Broken link in {path.name}: {local}'
    light = read('results/evidence/final_lighting_eval_20261120_211716_113812/verified_final_lighting_analysis.json')
    mh = read('results/evidence/mh_external_main_20261125/verified_mh_analysis.json')
    expected = {
        'final_lighting': {(r['condition'], int(r['seed']), r['lighting']): r for r in light['models']},
        'mh': {(c, int(r['seed']), factor): r for c, group in mh['conditions'].items()
               for factor in ('native', 'dark_input') for r in group[factor]['per_seed']},
    }
    checked_episodes = 0
    for label, count, ncases in [('final_lighting', 2100, 50), ('mh', 4200, 100)]:
        with (ROOT / f'results/tables/{label}_episodes.csv').open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == count and len({r['trial_id'] for r in rows}) == count
        grouped = defaultdict(list)
        for r in rows:
            success, steps = int(r['success']), int(r['steps'])
            assert success in (0, 1) and 1 <= steps <= 400
            assert r['termination'] == ('success' if success else 'horizon')
            assert success or steps == 400
            grouped[r['condition'], int(r['seed']), r['input']].append(r)
        assert set(grouped) == set(expected[label])
        all_cases = {r['case'] for r in rows}
        assert len(all_cases) == ncases
        for key, group in grouped.items():
            assert len(group) == ncases and {r['case'] for r in group} == all_cases
            record = expected[label][key]
            successes = sum(int(r['success']) for r in group)
            assert successes == record['successes'] and record['trials'] == ncases
            assert math.isclose(successes / ncases, record['success_rate'], abs_tol=1e-12)
        checked_episodes += len(rows)
    for c, group in mh['conditions'].items():
        for factor in ('native', 'dark_input'):
            g = group[factor]
            for metric in ('mse', 'success_rate'):
                values = [r[metric] for r in g['per_seed']]
                assert math.isclose(statistics.mean(values), g[metric]['mean'], abs_tol=1e-12)
                assert math.isclose(statistics.stdev(values), g[metric]['seed_sample_sd'], abs_tol=1e-12)
    for filename, value in expected_outputs().items():
        assert (ROOT / 'results/tables' / filename).read_bytes() == value.encode('utf-8'), filename
    print(f'REPOSITORY_VERIFIED: {len(manifest["files"])} file hashes, {len(python_files)} Python sources, '
          f'{checked_episodes} main episodes, source exports, internal documentation links, and summary tables')
    print('Scope: recorded results only; no GPU, checkpoint inference, or raw-prediction MSE recomputation.')


if __name__ == '__main__':
    main()
