"""Verify downloaded RQ2 smoke records; no remote access or training."""
import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path


def digest(data): return hashlib.sha256(data).hexdigest()


def unique(z, suffix):
    names = [n for n in z.namelist() if n.endswith('/'+suffix)]
    assert len(names) == 1, (suffix, names)
    return names[0]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/brightness_variance_smoke_latest.zip')
    p.add_argument('--parent-archive',type=Path,default=Path.home()/'Downloads/brightness_order_all_seeds_records.zip')
    args=p.parse_args()
    with zipfile.ZipFile(args.archive) as z, zipfile.ZipFile(args.parent_archive) as parent:
        assert z.testzip() is None and parent.testzip() is None
        raw=z.read(unique(z,'manifest.json'));m=json.loads(raw);mh=digest(raw)
        pmraw=parent.read(unique(parent,'manifest.json'));pm=json.loads(pmraw)
        assert digest(pmraw)==m['parent_manifest_sha256'] and m['status']=='audit_passed'
        assert m['experiment']=='brightness_variance'
        script=z.read('scripts/brightness_variance_pilot.py')
        assert digest(script)==m['builder_sha256']
        local_script=Path(__file__).with_name('brightness_variance_pilot.py')
        assert digest(local_script.read_bytes())==digest(script)
        assert m['datasets']['sigma005']==pm['outputs']['shuffled']
        assert (m['source_train_demos'],m['source_valid_demos'],m['derived_train_demos'],m['derived_valid_demos'])==(180,20,540,20)
        assert m['distribution']==dict(mean=.9,lower=.8,upper=1.,pre_truncation_sigmas=[.02,.05,.1])
        for seed in (1,2,3):
            oldraw=parent.read(unique(parent,f'shuffled_seed{seed}.json'));old=json.loads(oldraw)
            control=m['middle_models'][str(seed)]
            assert digest(oldraw)==control['config_sha256']==pm['configs'][f'shuffled_seed{seed}.json']
            oldrecord=json.loads(parent.read(unique(parent,f'main_seed{seed}_completed.json')))
            run=[r for r in oldrecord['runs'] if r['mode']=='shuffled']
            assert len(run)==1 and run[0]['checkpoint_sha256']==control['checkpoint_sha256']
            for condition in ('sigma002','sigma010'):
                name=f'{condition}_seed{seed}.json';data=z.read(unique(z,name));cfg=json.loads(data)
                assert digest(data)==m['configs'][name]
                assert cfg['train']['data']==[dict(path=m['datasets'][condition]['path'])]
                normalized=copy.deepcopy(cfg)
                normalized['experiment']['name']=old['experiment']['name']
                for key in ('data','output_dir'):normalized['train'][key]=old['train'][key]
                assert normalized==old, 'Main settings differ from archived control'
        summary=json.loads(z.read(unique(z,'smoke_completed.json')))
        assert summary['status']=='completed' and summary['manifest_sha256']==mh
        records={};logs={}
        for condition in ('sigma002','sigma010'):
            record=json.loads(z.read(unique(z,f'smoke_{condition}.json')))
            assert [r for r in summary['runs'] if r['condition']==condition]==[record]
            cfgraw=z.read(unique(z,f'{condition}_smoke.json'));cfg=json.loads(cfgraw)
            assert digest(cfgraw)==m['configs'][f'{condition}_smoke.json']==record['config_sha256']
            assert record['status']=='completed' and record['manifest_sha256']==mh
            assert record['runner_sha256']==digest(script)
            assert record['updates']==10 and record['training_seed']==1
            assert record['gpu']=='NVIDIA GB10' and record['checkpoint_cpu_deserialization']=='passed'
            assert cfg['train']['seed']==1 and cfg['train']['cuda']
            assert cfg['train']['num_epochs']==1 and cfg['experiment']['epoch_every_n_steps']==10
            assert not cfg['experiment']['validate'] and cfg['train']['hdf5_validation_filter_key'] is None
            assert not cfg['experiment']['rollout']['enabled']
            lograw=z.read(unique(z,f'logs/smoke_{condition}.log'));text=lograw.decode()
            assert digest(lograw)==record['log_sha256']
            assert 'finished run successfully!' in text and 'Traceback (most recent call last)' not in text
            assert re.findall(r'(?m)^Train Epoch (\d+)\s*\n',text)==['1']
            assert not re.search(r'(?m)^Validation Epoch ',text)
            assert re.search(r'100%\|[^\n]*10/10',text) and re.search(r'num_demos=540\b',text)
            pos=text.index('============= New Training Run with Config =============')
            printed=json.JSONDecoder().raw_decode(text[text.index('{',pos):])[0]
            assert printed==cfg, 'Runtime printed configuration differs'
            hit=re.search(r'(?m)^Train Epoch 1\s*\n',text)
            metrics=json.JSONDecoder().raw_decode(text[hit.end():].lstrip())[0]
            assert all(isinstance(v,(int,float)) and math.isfinite(v) for v in metrics.values())
            assert metrics['Loss']==metrics['L2_Loss']==record['loss']
            assert metrics['Policy_Grad_Norms']>0 and metrics['Optimizer/policy0_lr']==.0001
            duration=(datetime.fromisoformat(record['finished_utc'])-datetime.fromisoformat(record['started_utc'])).total_seconds()
            records[condition]=dict(loss=record['loss'],mean_gradient_norm=metrics['Policy_Grad_Norms'],
                elapsed_seconds=duration,checkpoint=record['checkpoint'],checkpoint_sha256=record['checkpoint_sha256'],
                python=record['python'],gpu=record['gpu'],torch=record['torch'],cuda=record['cuda'])
            logs[condition]=dict(gb10_capability_warning='cuda capability 12.1' in text,
                                 private_macro_warning='No private macro file found' in text)
        stats=m['empirical_coefficients']
        for key,value in stats.items():
            assert value['count']==25920 and .8<=value['min']<value['max']<=1.
            assert abs(value['mean']-.9)<.0002 and abs(value['variance']-value['std']**2)<1e-14
        assert stats['sigma002']['std']<stats['sigma005']['std']<stats['sigma010']['std']
        name=unique(z,'manifest.json').split('/')[0]
    out=Path(__file__).resolve().parent/'analysis'/name;out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(args.archive,out/'source_smoke_records.zip')
    result=dict(status='downloaded_records_verified',experiment=name,source_archive_sha256=digest(args.archive.read_bytes()),
        manifest_sha256=mh,configuration_comparison='All six new main configurations match archived controls except names/data/output paths',
        train_demos=540,valid_demos=20,training_coefficient_count=25920,empirical_coefficients=stats,
        smoke=records,warnings=logs,decision='Ready for six new main training runs; no performance conclusion',
        evidence_limit='HDF5 and checkpoints are not in this archive. Pixel/label/split/hash audit and deserialization are server-reported; archive/log/config hashes and parent record consistency verified locally.',
        not_checked=summary['not_checked'])
    (out/'verified_smoke_analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    rows=[]
    for key,sigma in [('sigma002',.02),('sigma005',.05),('sigma010',.10)]:
        s=stats[key];rows.append(f'| {sigma:.2f} | {s["mean"]:.6f} | {s["std"]:.6f} | {s["variance"]:.8f} | {s["min"]:.6f}–{s["max"]:.6f} |')
    note=f'''# RQ2 밝기 계수 분산 실험: 사전 검사 결과

실험 폴더: `{name}`. 서버 시험 학습은 한국시간 2026년 11월 18일 00:36:41~00:37:02에 수행되었다.

## 판정

데이터 생성 감사와 두 조건의 10회 시험 학습이 정상 완료되었다. 새 0.02·0.10 조건에서 seed 1~3 본 학습을 진행할 수 있다. 기존 0.05 조건은 데이터와 세 모델을 재사용한다. 본 학습이나 정책 성공률 평가를 완료한 결과는 아니다.

## 데이터 구성과 분포

원본 학습 시연 180개에서 시연별 3개 증강본을 만들어 학습 시연 540개를 구성했다. 검증 시연 20개는 원본을 유지했다. 각 조건에서 학습 프레임에 적용되는 계수는 25,920개다. 평균 0.9, 범위 0.8~1.0, 무작위 배치를 공통으로 두었다. 기존 계수의 분포 내 누적확률을 새 분포로 대응시켜 프레임별 상대 순서를 유지했다.

| 설정 표준편차(절단 전) | 실제 평균 | 실제 표준편차 | 실제 분산 | 실제 최솟값–최댓값 |
|---|---|---|---|---|
{chr(10).join(rows)}

실제 평균의 최대 차이는 약 {max(s['mean'] for s in stats.values())-min(s['mean'] for s in stats.values()):.8f}다. 평균은 거의 같고 계수의 퍼짐은 의도한 순서대로 커졌다. 0.10 조건의 실제 표준편차가 약 0.054인 이유는 0.8~1.0으로 범위를 제한했기 때문이다. 0.02 조건이 범위 끝값까지 도달하지 않은 것도 중앙에 집중되는 분포 특성에 부합한다. 계수 0.02·0.05·0.10을 이미지에 직접 곱한 것이 아니다.

인접 프레임 간 계수의 평균 절대 차이는 각각 {stats['sigma002']['mean_abs_step']:.6f}, {stats['sigma005']['mean_abs_step']:.6f}, {stats['sigma010']['mean_abs_step']:.6f}다. 분포를 넓히면 시간에 따른 밝기 변동 크기도 함께 커진다. 이후 성능 차이를 특정한 노이즈나 기억 메커니즘의 증거로 단정하지 않는다.

## 실제 시험 학습

두 조건 모두 NVIDIA GB10, 프로젝트 .venv, PyTorch 2.9.1+cu130, CUDA 빌드 13.0을 사용했다. seed 1, 1 epoch×10 updates, batch size 8로 실행했다. 학습 로그의 설정은 저장 설정과 일치했고, 훈련 loss와 평균 gradient norm은 유한했다. 검증과 시뮬레이터 평가는 실행하지 않았다.

- 0.02: 훈련 loss {records['sigma002']['loss']:.9f}, 평균 gradient norm {records['sigma002']['mean_gradient_norm']:.9f}, 실행 기록 시간 {records['sigma002']['elapsed_seconds']:.2f}초.
- 0.10: 훈련 loss {records['sigma010']['loss']:.9f}, 평균 gradient norm {records['sigma010']['mean_gradient_norm']:.9f}, 실행 기록 시간 {records['sigma010']['elapsed_seconds']:.2f}초.

두 로그 모두 finished run successfully!가 있으며 서버 완료 기록은 체크포인트 저장과 CPU 역직렬화 통과를 보고한다. 이 loss는 각 증강 학습 데이터에서 10회 업데이트 중 집계한 훈련 오차다. 공통 검증 데이터에서 측정한 최종 행동 예측 MSE가 아니므로 성능 순위를 매기지 않는다.

기존 GB10 capability 범위 경고와 private macro 미설정 안내가 남아 있다. 이번 두 학습에서는 오류 없이 정상 종료했으며, 이 결과가 GPU의 모든 연산에 대한 호환성을 보증하는 것은 아니다.

## 확인 근거와 한계

ZIP CRC, manifest·설정·학습 로그·실행 스크립트의 해시, 전체 완료 기록과 개별 완료 기록의 일치를 로컬에서 확인했다. 과거 RQ1 학습 기록 ZIP과 비교하여 기존 0.05 데이터/모델 식별값 및 본 학습 설정이 이어지는지도 확인했다. 새 본 학습 설정 6개는 실험명·데이터/출력 경로를 제외하고 기존 조건과 동일하다.

다운로드 ZIP에는 HDF5와 모델 가중치가 없다. 모든 픽셀·행동 정답·학습/검증 분리·기존 파일 해시 검사 및 실제 체크포인트 역직렬화는 서버 스크립트가 통과했다고 기록한 내용이며, 로컬에서 원본 HDF5나 실제 가중치를 다시 검사한 것은 아니다.

## 다음 단계

0.02·0.10 조건을 각각 seed 1~3으로 처음부터 학습한다. 각 모델은 기존과 동일하게 50 epochs×100 updates=5,000 updates를 사용하며, 이번 시험 학습 모델에서 이어서 학습하지 않는다. 총 6개 새 모델과 기존 0.05 모델 3개를 비교한다. 공통 원본 검증 데이터에서의 행동 예측 MSE와 동일한 평가 프로토콜의 기본/0.8배 밝기 입력에서 작업 성공률을 분석한다. 학습 seed별 결과를 보존하여 평균과 변동을 함께 확인한다.

## 노션 기록용 문단

밝기 계수 분산 실험의 사전 검사를 완료했다. 기존 무작위 배치 조건을 유지하면서 절단 전 표준편차 0.02·0.10의 증강 데이터를 생성하고, 기존 0.05 데이터를 대조군으로 재사용하도록 구성했다. 각 조건의 계수 25,920개를 확인한 결과 평균은 약 0.8999로 비슷하고 실제 표준편차는 약 0.0200·0.0440·0.0540으로 구분되었다. 서버 데이터 감사는 픽셀 변환·행동 정답·검증 데이터 보존 및 기존 파일 무결성 검사를 통과했다. 두 새 조건에서 BC-RNN을 10회씩 업데이트하여 GPU 학습과 모델 저장·역직렬화가 정상 동작함을 확인했다. 이번 결과는 실행 가능성 확인이며, 성능 비교는 이후 seed 1~3 본 학습 및 공통 조건 평가를 통해 진행한다.
'''
    note_path=out/'분산실험_사전검사_결과분석.md';note_path.write_text(note,encoding='utf-8')
    print(json.dumps(dict(status=result['status'],experiment=name,smoke=records,analysis_note=str(note_path)),indent=2,ensure_ascii=False))


if __name__=='__main__':main()
