"""Verify downloaded no-augmentation training records and freeze 21 model IDs."""
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
from datetime import datetime
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'research_completion_20261120'))
import matched_noaug as rules


def digest(b): return hashlib.sha256(b).hexdigest()


def prefix(z):
    n, = [n for n in z.namelist() if n.count('/') == 1 and n.endswith('/manifest.json')]
    return n.rsplit('/', 1)[0] + '/'


def log_config(text):
    start = text.index('============= New Training Run with Config =============')
    return json.JSONDecoder().raw_decode(text[text.index('{', start):])[0]


def main():
    downloads = Path.home() / 'Downloads'
    new_path = downloads / 'matched_noaug_training_latest.zip'
    old_paths = [downloads / n for n in ('brightness_order_all_seeds_records.zip', 'mixed_direction_training_records_latest.zip', 'brightness_variance_main_latest.zip')]
    expected = ['617b6eedea789b4405ac470f326667d8acbe19c447b0d8abd26ce7faff58e45c',
                '82278bda64fedef67652888bdbed9c5fe7a1f4d6b46a343d0f032e4773f02adf',
                '7beb0f00b97af8a3db4fc4f78829babb4fc2acecae272169eab48c713481a86a']
    for p, h in zip(old_paths, expected): assert digest(p.read_bytes()) == h
    archives = [zipfile.ZipFile(p) for p in (new_path, *old_paths)]
    registry, new_rows, epochs = [], [], []
    try:
        new, order, mixed, variance = archives
        for z in archives:
            assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
        nprefix, oprefix, mprefix, vprefix = map(prefix, archives)
        nraw = new.read(nprefix + 'manifest.json'); nm = json.loads(nraw)
        assert nm['status'] == 'audit_passed' and nm['parent_manifest_sha256'] == rules.PARENT_HASH
        assert nm['source_sha256'] == '13b57ca9be5087a0490045f5ae48d6544b9a3f2a6d7db6d3d1beba6f76837e79'
        assert nm['audit']['train_replicas'] == 540 and nm['audit']['train_frames'] == 25920 and nm['audit']['valid_frames'] == 1026
        runner = new.read('scripts/matched_noaug.py')
        assert runner == Path(rules.__file__).read_bytes() and digest(runner) == nm['builder_sha256']
        summary = json.loads(new.read(nprefix + 'main_completed.json'))
        assert summary['status'] == 'completed' and summary['manifest_sha256'] == digest(nraw)
        assert len(summary['runs']) == 3
        parent = json.loads(order.read(oprefix + 'manifest.json'))
        assert digest(order.read(oprefix + 'manifest.json')) == rules.PARENT_HASH
        template = json.loads(order.read(oprefix + 'shuffled_seed1.json'))

        def register(z, pre, condition, seed, record, config_name):
            cfgraw = z.read(pre + config_name); cfg = json.loads(cfgraw)
            assert digest(cfgraw) == record['config_sha256']
            assert cfg['train']['seed'] == seed and cfg['train']['num_epochs'] == 50
            assert rules.core_config(cfg) == rules.core_config(template), f'Settings differ: {condition} seed {seed}'
            rawlog = z.read(pre + 'logs/' + Path(record['log']).name)
            text = rawlog.decode('utf-8')
            assert log_config(text) == cfg
            assert re.search(r'num_demos=540\b', text) and re.search(r'num_demos=20\b', text)
            final = rules.parse_metrics(text, 50)
            assert Path(record['checkpoint']).name == 'model_epoch_50.pth' and record['checkpoint'] in text
            if 'log_sha256' in record: assert digest(rawlog) == record['log_sha256']
            registry.append(dict(model_id=f'{condition}_seed{seed}', condition=condition, seed=seed,
                checkpoint=record['checkpoint'], checkpoint_sha256=record['checkpoint_sha256'],
                config=record['config'], config_sha256=digest(cfgraw), config_content=cfg,
                training_log=record['log'], training_log_sha256=digest(rawlog),
                logged_epoch50_validation_mse=final['validation_mse']))
            return cfg, final, text

        for seed in (1, 2, 3):
            rec = json.loads(new.read(nprefix + f'main_noaug_seed{seed}_completed.json'))
            assert rec == next(r for r in summary['runs'] if r['training_seed'] == seed)
            assert rec['status'] == 'completed' and rec['phase'] == 'main' and rec['updates'] == 5000
            assert rec['manifest_sha256'] == digest(nraw) and rec['runner_sha256'] == digest(runner)
            assert rec['train_script_sha256'] == nm['train_script_sha256']
            assert rec['checkpoint_validation'] == 'passed' and rec['finite_weight_tensors'] == 490
            cfg, final, text = register(new, nprefix, 'noaug', seed, rec, f'noaug_seed{seed}.json')
            assert final == rec['metrics'] and digest(new.read(nprefix + f'noaug_seed{seed}.json')) == nm['configs'][f'noaug_seed{seed}.json']
            row = dict(seed=seed, final_train_mse=final['train_loss'], final_validation_mse=final['validation_mse'],
                       seconds=(datetime.fromisoformat(rec['finished_utc'])-datetime.fromisoformat(rec['started_utc'])).total_seconds())
            val = []
            for hit in re.finditer(r'(?m)^(Train|Validation) Epoch (\d+)\s*\n', text):
                record = json.JSONDecoder().raw_decode(text[hit.end():].lstrip())[0]
                epochs.append(dict(seed=seed, kind=hit[1], epoch=int(hit[2]), mse=record['L2_Loss']))
                if hit[1] == 'Validation' and int(hit[2]) >= 41: val.append(record['L2_Loss'])
            assert len(val) == 10
            row['last10_validation_mse_mean'] = statistics.mean(val)
            new_rows.append(row)
            overall = json.loads(order.read(oprefix + f'main_seed{seed}_completed.json'))
            assert overall['status'] == 'completed' and overall['manifest_sha256'] == rules.PARENT_HASH
            assert overall['train_script_sha256'] == nm['train_script_sha256']
            for condition in ('shuffled', 'brightening', 'darkening'):
                rec_old = next(r for r in overall['runs'] if r['mode'] == condition)
                register(order, oprefix, condition, seed, rec_old, f'{condition}_seed{seed}.json')
            rec_mix = json.loads(mixed.read(mprefix + f'main_seed{seed}_completed.json'))
            assert rec_mix['status'] == 'completed' and rec_mix['phase'] == 'main'
            assert rec_mix['manifest_sha256'] == digest(mixed.read(mprefix + 'manifest.json'))
            assert rec_mix['train_script_sha256'] == nm['train_script_sha256']
            register(mixed, mprefix, 'mixed', seed, rec_mix, f'mixed_seed{seed}.json')
            for condition in ('sigma002', 'sigma010'):
                rec_var = json.loads(variance.read(vprefix + f'main_{condition}_seed{seed}_completed.json'))
                assert rec_var['status'] == 'completed' and rec_var['phase'] == 'main'
                assert rec_var['manifest_sha256'] == digest(variance.read(vprefix + 'manifest.json'))
                assert rec_var['train_script_sha256'] == nm['train_script_sha256']
                register(variance, vprefix, condition, seed, rec_var, f'{condition}_seed{seed}.json')
        assert len(registry) == len({r['model_id'] for r in registry}) == len({r['checkpoint_sha256'] for r in registry}) == 21
        ordered_conditions = ['noaug','shuffled','brightening','darkening','mixed','sigma002','sigma010']
        registry.sort(key=lambda r: (ordered_conditions.index(r['condition']), r['seed']))
        out = ROOT / 'analysis' / nprefix.rstrip('/')
        out.mkdir(parents=True, exist_ok=True)
        for name in ('manifest.json','main_completed.json'):
            (out/name).write_bytes(new.read(nprefix+name))
        grouped = dict(mean_final_train_mse=statistics.mean(r['final_train_mse'] for r in new_rows),
            mean_final_validation_mse=statistics.mean(r['final_validation_mse'] for r in new_rows),
            seed_sd_final_validation_mse=statistics.stdev(r['final_validation_mse'] for r in new_rows),
            mean_last10_validation_mse=statistics.mean(r['last10_validation_mse_mean'] for r in new_rows),
            training_seconds=sum(r['seconds'] for r in new_rows))
        verification = dict(status='three_matched_noaug_models_verified',source=str(new_path),source_sha256=digest(new_path.read_bytes()),
            models=3,train_epoch_records=150,validation_epoch_records=150,total_updates=15000,
            settings_match_existing_models=True,source_data_audit='Server-recorded image/action/state preservation; HDF5 and weights are not in downloaded ZIP',
            checkpoint_note='Recorded hashes/validation checked against logs; actual checkpoints will be rehashed on server before common evaluation',
            rows=new_rows,summary=grouped,success_rates_measured=False)
        (out/'verified_training_analysis.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
        for name,rows in [('seed_metrics.csv',new_rows),('epoch_metrics.csv',epochs)]:
            with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        frozen = dict(status='model_identity_registry_not_performance_results',created_date_kst='2026-11-20',models=registry,
            source_dataset=nm['source'],source_sha256=nm['source_sha256'],
            source_train_demos=sorted({i['source'] for i in parent['train_mapping']},key=lambda n:int(n[5:])),
            source_valid_demos=[i['source'] for i in parent['valid_mapping']],
            source_archives=[dict(path=str(p),sha256=digest(p.read_bytes())) for p in (new_path,*old_paths)],
            not_included='No checkpoint selection from evaluation results; shuffled/sigma005 is one set of three models')
        target = ROOT / 'common_validation_20261120'
        target.mkdir(exist_ok=True)
        (target/'model_registry.json').write_text(json.dumps(frozen,ensure_ascii=False,indent=2),encoding='utf-8')
        sys.stdout.reconfigure(encoding='utf-8')
        print(json.dumps(dict(analysis=str(out),registry=str(target/'model_registry.json'),rows=new_rows,summary=grouped,models=21),ensure_ascii=False,indent=2))
    finally:
        for z in archives:z.close()


if __name__ == '__main__':main()
