"""Repair this specific pre-update smoke failure, preserving data and old evidence.

Run in the existing project using the ORIGINAL generator file for this dataset.
Does not regenerate data, load CUDA, train, or modify main-training configs.
"""
import argparse
import copy
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

MODES = ('shuffled', 'brightening', 'darkening')
ERROR = 'specified validation filter key valid, but config.experiment.validate is not set'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def repair(root):
    root = Path(root).resolve()
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest['status'] == 'audit_passed'
    marker = root / 'smoke_completed.json'
    previous = json.loads(marker.read_text(encoding='utf-8'))
    assert previous['status'] == 'failed' and previous['runs'] == [], 'Only repair the first, pre-training smoke failure'
    log = root / 'logs/smoke_shuffled_seed1.log'
    assert ERROR in log.read_text(encoding='utf-8'), 'This repair is for a different error'
    assert 'Train Epoch' not in log.read_text(encoding='utf-8'), 'Training updates may already have occurred'
    untouched = {name: digest(root / name) for name in manifest['configs'] if not name.endswith('_smoke.json')}
    changes = []
    for mode in MODES:
        path = root / f'{mode}_smoke.json'
        assert digest(path) == manifest['configs'][path.name], f'Config already changed: {path}'
        config = json.loads(path.read_text(encoding='utf-8'))
        assert not config['experiment']['validate']
        assert config['train']['hdf5_validation_filter_key'] == 'valid'
        assert config['train']['hdf5_filter_key'] == 'train'
        target = (Path(config['train']['output_dir']) / config['experiment']['name']).resolve()
        assert target.is_relative_to(root), f'Unexpected output outside experiment: {target}'
        assert not list(target.rglob('*.pth')), 'Existing checkpoint: inspect instead of automatically repairing'
        updated = copy.deepcopy(config)
        updated['train']['hdf5_validation_filter_key'] = None
        updated['experiment']['name'] += '_validationfix1'
        new_target = (Path(updated['train']['output_dir']) / updated['experiment']['name']).resolve()
        assert new_target.is_relative_to(root) and not new_target.exists()
        changes.append((path, updated))
    archive = root / 'repairs' / ('smoke_validation_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
    archive.mkdir(parents=True, exist_ok=False)
    shutil.copy2(manifest_path, archive / 'manifest_before.json')
    for path, _ in changes: shutil.copy2(path, archive / path.name)
    repair_record = dict(reason=ERROR, status='repairing', started_utc=datetime.now(timezone.utc).isoformat(),
                         repair_script_sha256=digest(__file__),
                         changes=['Smoke-only validation filter valid -> null',
                                  'Smoke experiment names use a new suffix; original failed output folders retained',
                                  'Failed marker and smoke logs archived, not deleted',
                                  'Datasets, generator hash, main configs and learning settings unchanged'])
    (archive / 'repair.json').write_text(json.dumps(repair_record, indent=2), encoding='utf-8')
    for path, config in changes:
        path.write_text(json.dumps(config, indent=2), encoding='utf-8')
        manifest['configs'][path.name] = digest(path)
    manifest.setdefault('repairs', []).append(dict(kind='smoke_validation_filter_fix', evidence=str(archive)))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for mode in MODES:
        path = root / 'logs' / f'smoke_{mode}_seed1.log'
        if path.exists(): path.rename(archive / path.name)
    marker.rename(archive / 'failed_smoke_completed.json')
    assert all(digest(root / name) == value for name, value in untouched.items())
    repair_record.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat())
    (archive / 'repair.json').write_text(json.dumps(repair_record, indent=2), encoding='utf-8')
    print('ORDER_SMOKE_VALIDATION_REPAIR_COMPLETED')
    print('Evidence preserved:', archive)
    print('Data and main-training configurations unchanged. GPU training NOT started.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    repair(parser.parse_args().experiment_dir)
