"""Verify three mixed training runs and package records with normalized paths.

Existing (possibly partial) ZIPs are retained. No dataset/model changes or GPU use.
"""
import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import datetime,timezone
from pathlib import Path


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def collect(experiment_dir,latest_path):
    root=Path(experiment_dir).resolve();latest=Path(latest_path).resolve()
    mp=root/'manifest.json';m=json.loads(mp.read_text(encoding='utf-8'))
    assert m['status']=='audit_passed' and m['condition']=='mixed_direction'
    files={mp};runs=[]
    for seed in (1,2,3):
        marker=root/f'main_seed{seed}_completed.json';r=json.loads(marker.read_text(encoding='utf-8'))
        assert r['status']=='completed' and r['phase']=='main' and r['training_seed']==seed
        assert r['manifest_sha256']==digest(mp)
        checkpoint,config,log=[Path(r[key]).resolve() for key in ('checkpoint','config','log')]
        assert all(p.is_relative_to(root) for p in (checkpoint,config,log)), 'Artifact outside experiment'
        assert checkpoint.name=='model_epoch_50.pth' and digest(checkpoint)==r['checkpoint_sha256']
        assert digest(config)==r['config_sha256']==m['configs'][config.name]
        cfg=json.loads(config.read_text(encoding='utf-8'))
        assert cfg['train']['seed']==seed and cfg['train']['num_epochs']==50
        assert cfg['experiment']['epoch_every_n_steps']==100
        assert 'finished run successfully' in log.read_text(encoding='utf-8',errors='replace').lower()
        files.update((marker,config,log))
        runs.append(dict(training_seed=seed,checkpoint=str(checkpoint),checkpoint_sha256=r['checkpoint_sha256'],
                         config_sha256=digest(config),log_sha256=digest(log)))
    for name in ('smoke_completed.json','mixed_smoke.json'):
        if (root/name).is_file():files.add(root/name)
    # Normalize and validate BEFORE creating any ZIP, unlike the original shell snippet.
    files=sorted(p.resolve() for p in files)
    assert all(p.is_relative_to(root) and p.is_file() for p in files)
    tag=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    archive=root/'mixed_training_records.zip';staging=root/f'mixed_training_records_collecting_{tag}.zip'
    audit=dict(status='verified',condition='mixed_direction',model_count=3,training_seeds=[1,2,3],
               collected_utc=datetime.now(timezone.utc).isoformat(),source_experiment=str(root),
               manifest_sha256=digest(mp),checkpoint_hashes_verified=True,policy_success_evaluated=False,runs=runs)
    with zipfile.ZipFile(staging,'x',zipfile.ZIP_DEFLATED) as z:
        for file in files:z.write(file,Path(root.name)/file.relative_to(root))
        z.writestr(f'{root.name}/collection_audit.json',json.dumps(audit,indent=2))
    with zipfile.ZipFile(staging) as z:assert z.testzip() is None and len(z.namelist())==len(files)+1
    if archive.exists():
        previous=root/f'mixed_training_records_previous_{tag}.zip'
        assert archive.resolve().is_relative_to(root) and previous.resolve().is_relative_to(root)
        archive.rename(previous);print('Previous ZIP preserved:',previous)
    staging.rename(archive)
    latest.parent.mkdir(parents=True,exist_ok=True)
    latest_staging=latest.with_name(latest.name+f'.{tag}.tmp')
    shutil.copyfile(archive,latest_staging);latest_staging.replace(latest)
    print('MIXED_DIRECTION_TRAINING_RECORDS_PACKAGED:',latest)
    return audit


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('outputs/mixed_direction_training_records_latest.zip'))
    args=parser.parse_args();collect(args.experiment_dir,args.output)
