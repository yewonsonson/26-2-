"""One new mixed-direction condition, same main training settings, no old-model replacement."""
import argparse
import json
import math
import re
import subprocess
import sys
from datetime import datetime,timezone
from pathlib import Path
from build_brightness_order_datasets import sha256_file


def verify_training_log(text,epochs,validate):
    decoder=json.JSONDecoder();records={'Train':{},'Validation':{}}
    for match in re.finditer(r'(?m)^(Train|Validation) Epoch (\d+)\s*\n',text):
        key,epoch=match[1],int(match[2]);assert epoch not in records[key]
        row=decoder.raw_decode(text[match.end():].lstrip())[0]
        assert math.isfinite(row['Loss']),f'Non-finite {key} loss'
        records[key][epoch]=row
    assert set(records['Train'])==set(range(1,epochs+1))
    assert set(records['Validation'])==(set(range(1,epochs+1)) if validate else set())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-dir',type=Path,required=True);p.add_argument('--phase',choices=['smoke','main'],required=True)
    p.add_argument('--seed',type=int,choices=[1,2,3],default=1);p.add_argument('--check-only',action='store_true')
    args=p.parse_args();root=args.experiment_dir.resolve()
    m=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    assert m['status']=='audit_passed' and m['condition']=='mixed_direction'
    assert sha256_file(m['dataset']['path'])==m['dataset']['sha256']
    assert sha256_file(Path(__file__).with_name('build_mixed_direction_dataset.py'))==m['builder_sha256']
    name='mixed_smoke.json' if args.phase=='smoke' else f'mixed_seed{args.seed}.json'
    path=root/name;assert sha256_file(path)==m['configs'][name]
    cfg=json.loads(path.read_text(encoding='utf-8'));epoch=1 if args.phase=='smoke' else 50
    assert args.phase!='smoke' or args.seed==1,'Smoke uses seed 1 only'
    assert cfg['train']['seed']==args.seed
    assert cfg['train']['data']==[dict(path=m['dataset']['path'])]
    assert cfg['train']['num_epochs']==epoch and cfg['experiment']['ckpt_path'] is None
    assert not cfg['experiment']['rollout']['enabled'] and cfg['algo']['rnn']['enabled']
    if args.phase=='smoke':
        assert not cfg['experiment']['validate'] and cfg['train']['hdf5_validation_filter_key'] is None
    else:
        assert cfg['experiment']['validate'] and cfg['train']['hdf5_validation_filter_key']=='valid'
    assert cfg['experiment']['epoch_every_n_steps']==(10 if args.phase=='smoke' else 100)
    target=Path(cfg['train']['output_dir'])/cfg['experiment']['name'];assert not target.exists(),f'Existing output: {target}'
    marker=root/('smoke_completed.json' if args.phase=='smoke' else f'main_seed{args.seed}_completed.json')
    assert not marker.exists(),'Existing phase record: inspect rather than retraining automatically'
    if args.phase=='main':
        smoke=json.loads((root/'smoke_completed.json').read_text(encoding='utf-8'))
        assert smoke['status']=='completed' and smoke['manifest_sha256']==sha256_file(root/'manifest.json')
        assert sha256_file(smoke['checkpoint'])==smoke['checkpoint_sha256']
    print(json.dumps(dict(status='preflight_passed',condition='mixed_direction',phase=args.phase,seed=args.seed,updates=10 if args.phase=='smoke' else 5000)),flush=True)
    if args.check_only:return
    assert Path(sys.prefix).resolve()==(Path.cwd()/'.venv').resolve(),'Activate project .venv'
    import torch
    assert torch.cuda.is_available()
    train_script=Path('repos/robomimic/robomimic/scripts/train.py').resolve();assert train_script.is_file()
    logs=root/'logs';logs.mkdir(exist_ok=True);log=logs/f'{args.phase}_mixed_seed{args.seed}.log'
    assert not log.exists()
    record=dict(status='running',condition='mixed_direction',phase=args.phase,training_seed=int(cfg['train']['seed']),
                started_utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=sha256_file(root/'manifest.json'),
                config=str(path),config_sha256=sha256_file(path),runner_sha256=sha256_file(__file__),train_script_sha256=sha256_file(train_script),
                log=str(log),python=sys.executable,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0))
    def save():marker.write_text(json.dumps(record,indent=2),encoding='utf-8')
    save()
    try:
        with log.open('x',encoding='utf-8') as file:
            proc=subprocess.Popen([sys.executable,'-u',str(train_script),'--config',str(path)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            try:
                for line in proc.stdout:print(line,end='',flush=True);file.write(line);file.flush()
                code=proc.wait()
            except BaseException:proc.terminate();proc.wait();raise
        assert code==0 and 'finished run successfully' in log.read_text(encoding='utf-8').lower(),f'Inspect {log}'
        verify_training_log(log.read_text(encoding='utf-8'),epoch,cfg['experiment']['validate'])
        checkpoints=list(target.rglob(f'model_epoch_{epoch}.pth'));assert len(checkpoints)==1
        record.update(status='completed',checkpoint=str(checkpoints[0]),checkpoint_sha256=sha256_file(checkpoints[0]),finished_utc=datetime.now(timezone.utc).isoformat());save()
    except BaseException as error:record.update(status='failed',error=f'{type(error).__name__}: {error}');save();raise
    print(f'MIXED_DIRECTION_{args.phase.upper()}_COMPLETED seed={args.seed}',flush=True)


if __name__=='__main__':main()
