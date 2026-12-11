"""Verify all nine completed models and package small records; never train."""
import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def collect(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    assert not destination.exists(), 'Choose a new ZIP filename'
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest['status'] == 'audit_passed'
    files = {manifest_path, root/'schedule_diagnostics.csv'}
    audit = dict(status='verified', collected_utc=datetime.now(timezone.utc).isoformat(),
                 source_experiment=str(root), model_count=0, training_seeds=[],
                 policy_success_evaluated=False, checkpoint_hashes_verified=True, runs=[])
    for seed in (1, 2, 3):
        marker = root / f'main_seed{seed}_completed.json'
        record = json.loads(marker.read_text(encoding='utf-8'))
        assert record['status'] == 'completed', f'Seed {seed} is not completed'
        assert record['training_seed'] == seed and record['phase'] == 'main'
        assert record['manifest_sha256'] == digest(manifest_path), 'Training manifest changed'
        assert len(record['runs']) == 3
        assert {r['mode'] for r in record['runs']} == {'shuffled','brightening','darkening'}
        files.add(marker)
        for run in record['runs']:
            checkpoint, config, log = map(Path, (run['checkpoint'],run['config'],run['log']))
            assert all(p.resolve().is_relative_to(root) for p in (checkpoint, config, log))
            assert checkpoint.name == 'model_epoch_50.pth' and digest(checkpoint) == run['checkpoint_sha256']
            assert digest(config) == run['config_sha256'] == manifest['configs'][config.name]
            cfg = json.loads(config.read_text(encoding='utf-8'))
            assert cfg['train']['seed'] == seed and run['training_seed'] == seed
            assert cfg['train']['num_epochs'] == 50 and cfg['experiment']['epoch_every_n_steps'] == 100
            assert not cfg['experiment']['rollout']['enabled']
            assert 'finished run successfully' in log.read_text(encoding='utf-8', errors='replace').lower()
            files.update((config, log))
            audit['runs'].append(dict(seed=seed, mode=run['mode'], checkpoint_sha256=run['checkpoint_sha256'],
                                      config_sha256=digest(config), log_sha256=digest(log)))
            audit['model_count'] += 1
        audit['training_seeds'].append(seed)
    if (root/'smoke_completed.json').exists(): files.add(root/'smoke_completed.json')
    if (root/'repairs').is_dir():
        files.update(p for p in (root/'repairs').rglob('*') if p.is_file() and p.suffix in ('.json','.log'))
    files.update(p for p in (root/'logs').glob('*.log') if p.is_file())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'x', zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(files):
            archive.write(file, Path(root.name)/file.relative_to(root))
        archive.writestr(str(Path(root.name)/'collection_audit.json'), json.dumps(audit,indent=2))
    with zipfile.ZipFile(destination) as archive: assert archive.testzip() is None
    print('ORDER_TRAINING_RECORDS_VERIFIED: 3 conditions x 3 seeds = 9 models')
    print('ZIP:', destination)
    print('No datasets/checkpoint weights included. No simulator performance measured.')
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    collect(args.experiment_dir, args.output)
