"""Run prepared order conditions sequentially; never connect to a server itself."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from build_brightness_order_datasets import MODES, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir', type=Path, required=True)
    parser.add_argument('--phase', choices=['smoke', 'main'], required=True)
    parser.add_argument('--seed', type=int, choices=[1, 2, 3], default=1)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = args.experiment_dir.resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'audit_passed'
    assert sha256_file(manifest['source']) == manifest['source_sha256'], 'Source dataset changed'
    assert sha256_file(Path(__file__).with_name('build_brightness_order_datasets.py')) == manifest['generator_sha256']
    # Cyclic order prevents always training the same condition first across seeds.
    offset = (args.seed - 1) % len(MODES) if args.phase == 'main' else 0
    order = MODES[offset:] + MODES[:offset]
    configs = []
    for mode in order:
        info = manifest['outputs'][mode]
        assert sha256_file(info['path']) == info['sha256'], f'{mode} dataset changed'
        filename = f'{mode}_smoke.json' if args.phase == 'smoke' else f'{mode}_seed{args.seed}.json'
        path = root / filename
        assert sha256_file(path) == manifest['configs'][filename], f'Config changed: {filename}'
        config = json.loads(path.read_text(encoding='utf-8'))
        assert config['train']['data'] == [{'path': info['path']}]
        validation_key = config['train'].get('hdf5_validation_filter_key')
        assert validation_key is None or config['experiment']['validate'], 'Validation filter requires experiment.validate=True'
        if args.phase == 'smoke':
            assert not config['experiment']['validate'] and validation_key is None
        assert config['experiment']['ckpt_path'] is None
        assert config['algo']['rnn']['enabled'] and not config['experiment']['rollout']['enabled']
        assert config['train']['num_epochs'] == (1 if args.phase == 'smoke' else 50)
        target = Path(config['train']['output_dir']) / config['experiment']['name']
        assert not target.exists(), f'Training output already exists; inspect it instead of silently retraining: {target}'
        configs.append((mode, path, config, target))
    if args.phase == 'main':
        evidence = json.loads((root / 'smoke_completed.json').read_text(encoding='utf-8'))
        assert evidence['status'] == 'completed' and len(evidence['runs']) == 3, 'Complete smoke first'
        assert evidence['manifest_sha256'] == sha256_file(root / 'manifest.json'), 'Smoke used a different manifest'
        for run in evidence['runs']:
            assert sha256_file(run['checkpoint']) == run['checkpoint_sha256'], 'Smoke checkpoint changed'
    print(json.dumps(dict(status='preflight_passed', phase=args.phase, seed=args.seed,
                          conditions=list(order), total_updates_per_condition=10 if args.phase == 'smoke' else 5000), indent=2), flush=True)
    if args.check_only:
        print('CHECK_ONLY: CUDA and training were NOT executed.'); return
    assert Path(sys.prefix).resolve() == (Path.cwd() / '.venv').resolve(), 'Activate this project .venv first'
    train_script = Path('repos/robomimic/robomimic/scripts/train.py').resolve()
    assert train_script.is_file()
    import torch
    assert torch.cuda.is_available(), 'CUDA unavailable in this Python'
    log_dir = root / 'logs'; log_dir.mkdir(exist_ok=True)
    marker = root / ('smoke_completed.json' if args.phase == 'smoke' else f'main_seed{args.seed}_completed.json')
    assert not marker.exists(), 'This phase has a previous run record; inspect before rerunning'
    record = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                  phase=args.phase, training_seed=args.seed, manifest_sha256=sha256_file(root / 'manifest.json'),
                  runner_sha256=sha256_file(__file__), train_script_sha256=sha256_file(train_script),
                  python=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(0), runs=[])
    def save(): marker.write_text(json.dumps(record, indent=2), encoding='utf-8')
    save()
    try:
        for mode, path, config, target in configs:
            log = log_dir / f'{args.phase}_{mode}_seed{args.seed}.log'
            assert not log.exists(), f'Log already exists: {log}'
            print(f'\nSTART {args.phase} {mode} seed={args.seed}; log={log}', flush=True)
            with log.open('x', encoding='utf-8') as file:
                process = subprocess.Popen([sys.executable, '-u', str(train_script), '--config', str(path)],
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                           encoding='utf-8', errors='replace')
                try:
                    for line in process.stdout:
                        print(line, end='', flush=True); file.write(line); file.flush()
                    returncode = process.wait()
                except BaseException:
                    process.terminate(); process.wait(); raise
            assert returncode == 0, f'Training process failed; inspect {log}'
            text = log.read_text(encoding='utf-8')
            assert 'finished run successfully' in text.lower(), f'No training success marker; inspect {log}'
            epoch = config['train']['num_epochs']
            checkpoints = list(target.rglob(f'model_epoch_{epoch}.pth'))
            assert len(checkpoints) == 1, f'Expected one final checkpoint under {target}, got {checkpoints}'
            checkpoint = checkpoints[0]
            record['runs'].append(dict(mode=mode, training_seed=config['train']['seed'],
                                       config=str(path), config_sha256=sha256_file(path), log=str(log),
                                       checkpoint=str(checkpoint), checkpoint_sha256=sha256_file(checkpoint)))
            save()
        record.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat()); save()
    except BaseException as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}'); save(); raise
    print(f'ORDER_{args.phase.upper()}_COMPLETED seed={args.seed}; record={marker}', flush=True)


if __name__ == '__main__': main()
