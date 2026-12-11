"""Verify nine archived BC-RNN logs and analyze RQ2 training; no GPU execution."""
import argparse
import copy
import csv
import hashlib
import json
import math
import re
import shutil
import statistics as st
import sys
import zipfile
from pathlib import Path

from analyze_brightness_variance_smoke import unique
from run_brightness_variance_training import PLAN,EXPECTED_MANIFEST,LEGACY_RUNNER_SHA256,metrics

CONDITIONS=[('sigma002',.02),('sigma005',.05),('sigma010',.10)]


def digest(data):return hashlib.sha256(data).hexdigest()


def parse(text):
    final=metrics(text);rows={'Train':{},'Validation':{}}
    for hit in re.finditer(r'(?m)^(Train|Validation) Epoch (\d+)\s*\n',text):
        row=json.JSONDecoder().raw_decode(text[hit.end():].lstrip())[0]
        rows[hit[1]][int(hit[2])]=row
    return rows,final


def normalized(cfg):
    result=copy.deepcopy(cfg)
    result['experiment'].pop('name');result['train'].pop('data');result['train'].pop('output_dir')
    return result


def printed_config(text):
    start=text.index('============= New Training Run with Config =============')
    return json.JSONDecoder().raw_decode(text[text.index('{',start):])[0]


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=Path.home()/'Downloads/brightness_variance_main_latest.zip')
    p.add_argument('--parent-archive',type=Path,default=Path.home()/'Downloads/brightness_order_all_seeds_records.zip')
    args=p.parse_args();final_rows=[];epoch_rows=[];curve={};identities={};runtime={};warnings={}
    with zipfile.ZipFile(args.archive) as new,zipfile.ZipFile(args.parent_archive) as old:
        assert new.testzip() is None and old.testzip() is None
        raw=new.read(unique(new,'manifest.json'));m=json.loads(raw);manifest_hash=digest(raw)
        assert manifest_hash==EXPECTED_MANIFEST and m['status']=='audit_passed'
        parent_raw=old.read(unique(old,'manifest.json'));parent=json.loads(parent_raw)
        assert digest(parent_raw)==m['parent_manifest_sha256']
        assert m['datasets']['sigma005']==parent['outputs']['shuffled']
        runner_hash=digest(new.read('scripts/run_brightness_variance_training.py'))
        pilot_hash=digest(new.read('scripts/brightness_variance_pilot.py'))
        assert runner_hash==digest(Path(__file__).with_name('run_brightness_variance_training.py').read_bytes())
        assert pilot_hash==m['builder_sha256']
        summary=json.loads(new.read(unique(new,'main_completed.json')))
        batch=json.loads(new.read(unique(new,'main_batch_status.json')))
        assert summary['status']==batch['status']=='completed'
        assert summary['manifest_sha256']==batch['manifest_sha256']==manifest_hash
        assert summary['plan']==[dict(condition=c,seed=s) for c,s in PLAN]
        assert len(summary['runs'])==6 and len(batch['completed'])==len(set(batch['completed']))==6
        assert set(batch['completed'])=={f'{c}_seed{s}' for c,s in PLAN}
        config_base={s:json.loads(old.read(unique(old,f'shuffled_seed{s}.json'))) for s in (1,2,3)}
        for condition,sigma in CONDITIONS:
            for seed in (1,2,3):
                is_new=condition!='sigma005';archive=new if is_new else old
                mode=condition if is_new else 'shuffled';name=f'{mode}_seed{seed}.json'
                config_raw=archive.read(unique(archive,name));cfg=json.loads(config_raw)
                expected_digest=m['configs'][name] if is_new else parent['configs'][name]
                assert digest(config_raw)==expected_digest
                assert normalized(cfg)==normalized(config_base[seed]), 'Architecture/optimizer/protocol differs'
                assert cfg['train']['num_epochs']==50 and cfg['train']['seed']==seed and cfg['train']['batch_size']==8
                assert cfg['experiment']['epoch_every_n_steps']==100 and cfg['experiment']['validation_epoch_every_n_steps']==10
                assert cfg['train']['seq_length']==10 and cfg['experiment']['validate']
                assert cfg['train']['hdf5_validation_filter_key']=='valid' and cfg['train']['hdf5_filter_key']=='train'
                assert cfg['experiment']['ckpt_path'] is None and not cfg['experiment']['rollout']['enabled']
                dataset=m['datasets'][condition]['path']
                assert cfg['train']['data']==[dict(path=dataset)]
                log_raw=archive.read(unique(archive,f'logs/main_{mode}_seed{seed}.log'));text=log_raw.decode()
                assert printed_config(text)==cfg, 'Runtime printed configuration differs'
                assert re.search(r'num_demos=540\b',text) and re.search(r'num_demos=20\b',text)
                records,final=parse(text)
                if is_new:
                    record=json.loads(new.read(unique(new,f'main_{mode}_seed{seed}_completed.json')))
                    assert [r for r in summary['runs'] if r['condition']==condition and r['training_seed']==seed]==[record]
                    assert record['status']=='completed' and record['manifest_sha256']==manifest_hash and record['updates']==5000
                    assert record['runner_sha256']==runner_hash and record['pilot_sha256']==pilot_hash
                    assert record['config_sha256']==digest(config_raw) and record['log_sha256']==digest(log_raw)
                    assert record['final_metrics']==final and record['checkpoint_cpu_deserialization']=='passed'
                    assert record['checkpoint_config_validation']==dict(status='passed',permitted_runtime_fields={
                        'algo.optim_params.policy.num_epochs':50,'algo.optim_params.policy.num_train_batches':100})
                    if condition=='sigma002' and seed==1:
                        saved_old=json.loads(new.read(unique(new,'original_first_model_record.json')))
                        assert record['training_runner_sha256']==saved_old['runner_sha256']==LEGACY_RUNNER_SHA256
                        assert saved_old['error']==record['recovery']['original_error']=='AssertionError: Checkpoint saved configuration differs'
                        assert saved_old['started_utc']==record['started_utc'] and saved_old['config_sha256']==record['config_sha256']
                        assert digest(new.read(unique(new,'original_runner.py')))==LEGACY_RUNNER_SHA256
                else:
                    overall=json.loads(old.read(unique(old,f'main_seed{seed}_completed.json')))
                    assert overall['status']=='completed' and overall['manifest_sha256']==m['parent_manifest_sha256']
                    record=[r for r in overall['runs'] if r['mode']=='shuffled'][0]
                    assert record['config_sha256']==digest(config_raw)
                    control=m['middle_models'][str(seed)]
                    assert control['checkpoint_sha256']==record['checkpoint_sha256'] and control['config_sha256']==digest(config_raw)
                    assert overall['train_script_sha256']==summary['runs'][0]['train_script_sha256']
                assert Path(record['checkpoint']).name=='model_epoch_50.pth' and record['checkpoint'] in text
                identities[f'{condition}_seed{seed}']=dict(checkpoint=record['checkpoint'],checkpoint_sha256=record['checkpoint_sha256'],
                    config_sha256=digest(config_raw),log_sha256=digest(log_raw),recovered=bool(record.get('recovery')))
                runtime[f'{condition}_seed{seed}']={k:record.get(k) for k in ('python','torch','cuda','gpu')}
                warnings[f'{condition}_seed{seed}']=dict(gb10_capability_warning='cuda capability 12.1' in text,
                                                     private_macro_warning='No private macro file found' in text)
                train={e:r['L2_Loss'] for e,r in records['Train'].items()}
                valid={e:r['L2_Loss'] for e,r in records['Validation'].items()}
                best=min(valid,key=valid.get)
                final_rows.append(dict(condition=condition,configured_sigma=sigma,seed=seed,
                    final_train_mse=train[50],final_validation_mse=valid[50],final_validation_minus_train=valid[50]-train[50],
                    validation_last10_epoch_mean=st.mean(valid[e] for e in range(41,51)),
                    train_last10_epoch_mean=st.mean(train[e] for e in range(41,51)),
                    validation_epoch31_40_mean=st.mean(valid[e] for e in range(31,41)),
                    best_validation_epoch_diagnostic_only=best,best_validation_mse_diagnostic_only=valid[best],
                    epoch1_train_mse=train[1],epoch1_validation_mse=valid[1]))
                for e in range(1,51):epoch_rows.append(dict(condition=condition,configured_sigma=sigma,seed=seed,epoch=e,
                                                          updates=e*100,train_mse=train[e],validation_mse=valid[e]))
                curve[(condition,seed)]=(train,valid)
        experiment=unique(new,'manifest.json').split('/')[0]
    grouped={}
    for condition,sigma in CONDITIONS:
        rows=[r for r in final_rows if r['condition']==condition]
        values=[r['final_validation_mse'] for r in rows]
        grouped[condition]=dict(configured_sigma=sigma,n_training_seeds=3,mean_validation_mse=st.mean(values),
            sample_sd_validation_mse=st.stdev(values),mean_train_mse=st.mean(r['final_train_mse'] for r in rows),
            mean_validation_last10=st.mean(r['validation_last10_epoch_mean'] for r in rows),
            sample_sd_validation_last10=st.stdev(r['validation_last10_epoch_mean'] for r in rows),
            mean_train_last10=st.mean(r['train_last10_epoch_mean'] for r in rows))
    paired=[]
    for condition in ('sigma002','sigma010'):
        for seed in (1,2,3):
            current=next(r for r in final_rows if r['condition']==condition and r['seed']==seed)
            base=next(r for r in final_rows if r['condition']=='sigma005' and r['seed']==seed)
            delta=current['final_validation_mse']-base['final_validation_mse']
            paired.append(dict(condition=condition,seed=seed,delta_vs_sigma005=delta,
                               relative_change_percent=100*delta/base['final_validation_mse']))
    baseline=grouped['sigma005']
    for condition in grouped:
        g=grouped[condition]
        g['final_relative_change_vs_sigma005_percent']=100*(g['mean_validation_mse']/baseline['mean_validation_mse']-1)
        g['last10_relative_change_vs_sigma005_percent']=100*(g['mean_validation_last10']/baseline['mean_validation_last10']-1)
    out=Path(__file__).resolve().parent/'analysis'/experiment;out.mkdir(parents=True,exist_ok=True)
    shutil.copy2(args.archive,out/'source_main_records.zip')
    shutil.copy2(args.parent_archive,out/'source_parent_training_records.zip')
    result=dict(status='nine_model_training_records_verified',experiment=experiment,manifest_sha256=manifest_hash,
        source_main_archive_sha256=digest(args.archive.read_bytes()),source_parent_archive_sha256=digest(args.parent_archive.read_bytes()),
        new_runs=6,reused_models=3,epochs_per_model=50,updates_per_model=5000,
        empirical_coefficients=m['empirical_coefficients'],summary=grouped,seed_metrics=final_rows,paired_seed_differences=paired,
        model_identities=identities,runtime=runtime,warnings=warnings,
        selection_rule='Final epoch 50 is primary. Last-10-epoch means and best epoch are descriptive only; never replacement checkpoints.',
        limits=['Only three training seeds and one fixed augmentation coefficient realization per spread',
                'Validation MSE is ten sampled batches per epoch, not exhaustive full validation or rollout success',
                'Corresponding seed labels do not establish identical validation minibatch indices or simulator states',
                'Actual HDF5/model weights remain on server; hash/deserialization checks are server reports',
                'Spread changes also change adjacent coefficient differences; no proof of noise or memory mechanism'],
        task_success_evaluation='not run')
    (out/'verified_training_analysis.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    write_csv(out/'seed_metrics.csv',final_rows);write_csv(out/'epoch_metrics.csv',epoch_rows)
    write_csv(out/'paired_seed_differences.csv',paired)
    plot(out,curve,final_rows,grouped)
    note(out,result)
    print(json.dumps(dict(status=result['status'],summary=grouped,paired=paired,analysis_folder=str(out)),indent=2,ensure_ascii=False))


def plot(out,curve,rows,summary):
    sys.path.insert(0,str(Path(__file__).with_name('.analysis_dependencies')))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter
    font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11})
    colors=['#2766AE','#DF821B','#23956B']
    fig,ax=plt.subplots(figsize=(9.5,5.6),dpi=170)
    for seed,style in zip((1,2,3),('o','s','^')):
        y=[next(r['final_validation_mse'] for r in rows if r['condition']==c and r['seed']==seed) for c,s in CONDITIONS]
        ax.plot(range(3),y,marker=style,lw=1.2,alpha=.7,label=f'seed {seed}')
    means=[summary[c]['mean_validation_mse'] for c,s in CONDITIONS]
    sd=[summary[c]['sample_sd_validation_mse'] for c,s in CONDITIONS]
    ax.errorbar(range(3),means,yerr=sd,fmt='D',color='#20252A',ms=7,capsize=6,lw=2,label='평균 ± seed 간 표본 표준편차')
    for x,y in enumerate(means):ax.annotate(f'{y:.5f}',(x,y),xytext=(10,4),textcoords='offset points',fontsize=11,fontweight='bold')
    ax.set(xticks=[0,1,2],xticklabels=['0.02','0.05 (기존)','0.10'],xlabel='설정 표준편차 (절단 전)',
           ylabel='원본 검증 데이터의 행동 MSE ↓',title='밝기 계수 분산 조건별 최종 검증 MSE — epoch 50')
    ax.set_ylim(0,.1);ax.set_xlim(-.15,2.35);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9,loc='upper left')
    fig.text(.5,.015,'조건별 학습 seed 3개 · 오차막대는 신뢰구간이 아님 · 작업 성공률은 아직 미평가',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.045,1,1))
    fig.savefig(out/'분산조건별_최종검증MSE.png');fig.savefig(out/'분산조건별_최종검증MSE.svg');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7),dpi=160,sharex=True,sharey='row')
    for column,seed in enumerate((1,2,3)):
        for (condition,sigma),color in zip(CONDITIONS,colors):
            train,valid=curve[(condition,seed)]
            axes[0,column].plot(range(1,51),[train[e] for e in range(1,51)],color=color,label=f'σ={sigma:.2f}',lw=1.2)
            axes[1,column].plot(range(1,51),[valid[e] for e in range(1,51)],color=color,lw=1.2)
        axes[0,column].set_title(f'seed {seed}');axes[0,column].set_yscale('log')
        axes[0,column].yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value:g}'))
        axes[0,column].yaxis.set_minor_formatter(FuncFormatter(lambda value,pos:''))
        axes[1,column].set_xlabel('epoch (100회 업데이트/epoch)')
        for row in (0,1):axes[row,column].grid(alpha=.2)
    # Set shared limits only after adding all seeds; early set_ylim disables autoscaling.
    all_validation=[value for train,valid in curve.values() for value in valid.values()]
    axes[1,0].set_ylim(0,max(all_validation)*1.06)
    axes[0,0].set_ylabel('훈련 행동 MSE (로그 축)');axes[1,0].set_ylabel('원본 검증 행동 MSE')
    axes[0,0].legend(fontsize=9);fig.suptitle('학습 곡선: 모든 seed·epoch을 보존한 비교',fontsize=16)
    fig.text(.5,.008,'검증은 epoch마다 10배치 · 곡선은 원시 기록이며 평활화하지 않음 · 최종 비교 모델은 epoch 50으로 고정',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.025,1,.96));fig.savefig(out/'분산조건별_학습곡선.png');plt.close(fig)


def note(out,r):
    g=r['summary'];rows=r['seed_metrics']
    final_table=[];last10_table=[]
    for condition,sigma in CONDITIONS:
        values=[next(x['final_validation_mse'] for x in rows if x['condition']==condition and x['seed']==s) for s in (1,2,3)]
        a=g[condition]
        final_table.append(f'| {sigma:.2f} | '+ ' | '.join(f'{v:.6f}' for v in values)+f' | {a["mean_validation_mse"]:.6f} ± {a["sample_sd_validation_mse"]:.6f} |')
        last10_table.append(f'| {sigma:.2f} | {a["mean_train_mse"]:.6f} | {a["mean_validation_last10"]:.6f} | {a["sample_sd_validation_last10"]:.6f} |')
    high2=next(x for x in rows if x['condition']=='sigma010' and x['seed']==2)
    text=f'''# RQ2 밝기 계수 분산 실험: 본 학습 결과 분석

대상 실험: `{r['experiment']}`. 원본 다운로드 ZIP과 기존 RQ1 학습 ZIP을 직접 읽어 분석했다. 새 모델 6개와 기존 0.05 모델 3개, 총 9개 모델의 450개 epoch(학습·검증 지표 각 450개)을 확인했다. 정책의 작업 성공률은 아직 측정하지 않았다.

## 1. 실험 질문과 통제 조건

밝기 계수의 이론상 평균 0.9와 허용 범위 0.8~1.0, 시연 내 무작위 배치를 공통으로 두고 절단 전 표준편차 0.02·0.05·0.10을 비교한다. 기존 0.05 계수의 누적확률 위치를 새 분포에 대응시켜 같은 프레임에서 상대적 계수 순서를 유지했다. 실제 표준편차는 약 0.019979·0.044004·0.054005이며, 세 조건 평균은 약 0.8999다. 분포를 넓히면 인접 프레임 간 변화 크기도 커지므로 특정한 노이즈 또는 기억 메커니즘을 분리한 실험은 아니다.

각 조건은 원본 학습 시연 180개×증강본 3개=540개, 원본 검증 시연 20개를 사용한다. BC-RNN을 seed 1~3으로 각각 50 epochs×100 updates=5,000회 업데이트했다. batch size 8, sequence length 10, 학습률 0.0001과 나머지 모델·학습 설정은 기존 대조군과 동일하다. 원본 검증 데이터에서 epoch당 10배치의 행동 MSE를 기록했다. epoch은 전체 데이터 순회 횟수가 아닌 설정상 100 update의 기록 단위다.

## 2. 완료 및 무결성 확인

새 6개 모두 정상 종료했고, 50개 학습 epoch와 50개 검증 epoch의 지표가 중복·누락 없이 존재하며 모두 유한하다. 실행 로그의 입력 설정이 저장 설정과 일치한다. 새 학습의 설정은 실험명·데이터/출력 경로를 제외하면 동일 seed의 기존 조건과 같다. 공식 train.py의 해시도 기존 대조군과 일치한다.

첫 모델 0.02/seed 1은 학습 완료 후 설정 검사에서 멈췄으나, 실행 중 추가된 optimizer num_epochs=50·num_train_batches=100 두 필드만 차이가 있음을 확인하여 재학습 없이 복구했다. 원래 실패 기록과 원래 runner의 백업 및 복구 이력이 ZIP에 들어 있다. 수정된 검사에서는 그 두 정확한 값만 허용하고 나머지 설정 차이는 계속 거부했다.

로컬에서 ZIP CRC와 manifest·설정·로그·스크립트 해시 및 개별/전체 완료 기록의 일치를 검증했다. 실제 HDF5와 모델 가중치는 ZIP에 없으므로 픽셀 감사·저장 모델 역직렬화·가중치 해시 검사는 서버 완료 기록을 근거로 확인한 내용이다. 각 모델의 정확한 서버 경로와 해시는 verified_training_analysis.json에 보존했다.

## 3. 사전에 정한 주 결과: epoch 50 검증 MSE

낮을수록 원본 검증 시연의 전문가 행동을 더 가깝게 예측했다는 의미다. 연속 행동 예측 오차이며 정확도(%)나 작업 성공률이 아니다. 최종 모델 선택은 사전 계획대로 epoch 50으로 유지했다.

| 설정 표준편차 | seed 1 | seed 2 | seed 3 | 평균 ± seed 간 표본 표준편차 |
|---|---:|---:|---:|---:|
{chr(10).join(final_table)}

시험한 세 조건 중 0.05가 최종 검증 MSE 평균과 seed 간 변동이 가장 작았다. 평균을 기준으로 0.02는 0.05보다 {g['sigma002']['final_relative_change_vs_sigma005_percent']:.1f}%, 0.10은 {g['sigma010']['final_relative_change_vs_sigma005_percent']:.1f}% 높은 오차를 보였다. 이는 절대 MSE의 상대 변화이며 성공률 차이가 아니다. 같은 seed 번호끼리 비교하면 0.02는 세 경우 모두 0.05보다 높았고, 0.10은 seed 1·2에서 높고 seed 3에서 낮았다. 따라서 0.05가 모든 개별 seed에서 이긴 것은 아니다.

이 표의 표준편차는 학습 seed 사이 결과의 표본 표준편차다. 이미지에 적용한 밝기 계수 분포의 표준편차와 다른 개념이며 신뢰구간도 아니다. 조건별 seed가 세 개이므로 통계적 유의성이나 일반적인 최적 표준편차를 확정하지 않는다.

## 4. 학습 곡선과 마지막 epoch의 변동

9개 모두 첫 epoch보다 마지막 epoch의 훈련 MSE가 낮아졌다. 최종 훈련 MSE는 모두 약 0.005~0.011로 학습은 진행되었다. 다만 훈련 MSE가 낮다고 원본 검증 MSE나 실제 작업 능력이 반드시 좋아지는 것은 아니다. 아래 훈련 MSE는 조건별 서로 다른 증강 이미지에서 측정되므로 공통 입력에 대한 성능으로 취급하지 않는다.

| 설정 표준편차 | 최종 훈련 MSE 평균 | epoch 41~50 검증 MSE 평균 | 후반 평균의 seed 간 표본 표준편차 |
|---|---:|---:|---:|
{chr(10).join(last10_table)}

마지막 10 epoch를 평균한 기술통계에서도 0.05가 가장 낮았지만, 0.10과의 차이는 약 {g['sigma010']['last10_relative_change_vs_sigma005_percent']:.1f}%로 줄었다(최종 한 시점에서는 {g['sigma010']['final_relative_change_vs_sigma005_percent']:.1f}%). 0.02와의 후반 평균 차이는 약 {g['sigma002']['last10_relative_change_vs_sigma005_percent']:.1f}%다. 최종 한 시점에서 계산한 효과 크기가 학습 후반 전체를 대표한다고 보기는 어렵다.

특히 0.10/seed 2는 epoch 50의 검증 MSE가 {high2['final_validation_mse']:.6f}인 반면, 마지막 10 epoch의 평균은 {high2['validation_last10_epoch_mean']:.6f}, 최소 기록은 epoch {high2['best_validation_epoch_diagnostic_only']}의 {high2['best_validation_mse_diagnostic_only']:.6f}다. 따라서 최종 값 하나만 보고 이 모델이 계속 학습에 실패했다고 단정하지 않는다. 검증은 매 epoch 10배치로 집계했고, 모델 변화와 평가 배치 변동의 기여를 현재 로그로 분리하지 못한다.

후반 평균은 여러 모델 시점의 오차를 평균한 보조 진단이다. epoch 50 모델을 전체 검증 데이터로 다시 평가한 값도 아니고 앙상블 모델의 성능도 아니다. 최소 오차 epoch와 후반 평균을 확인했다고 최종 평가 모델을 교체하지 않는다. 큰 오차가 나온 seed 2도 제거하거나 잘 나올 때까지 재학습하지 않는다. 훈련·검증 격차만으로 과적합의 원인을 확정하지 않는다.

## 5. 현재 가능한 해석

이번 Lift PH·BC-RNN·기본 밝기 검증 조건에서 중간 수준의 밝기 계수 퍼짐(설정 표준편차 0.05)이 비교한 세 조건 중 가장 낮은 평균 최종 행동 예측 MSE를 보였다. 더 넓게 증강했다고 기본 입력의 모방 오차가 일관되게 낮아지는 결과는 아니었다. 반대로 이것만으로 강한 증강이 어두운 입력에서 불리하다고 말할 수도 없다. 최종 검증 MSE의 seed별 변동과 epoch별 변동이 있으므로 결과는 탐색적 관찰로 제시한다.

검증 대상은 전문가 시연에서 주어진 관측이다. 시뮬레이터에서 모델이 자기 행동으로 다음 상태를 바꾸며 작업을 수행하는 성공률과는 다르다. 어두운 입력에 대한 강건성과 실제 집기 성공 여부는 별도 rollout으로 확인해야 한다. 이 결과만으로 정규화 효과, causal confusion, RNN 기억의 활용 방식 등 원인을 입증하지 않는다.

## 6. 다음 실험

현재 데이터와 모델을 유지하고 9개 epoch 50 모델의 작업 성공률 평가로 진행한다. 기존과 같은 초기 상태 50개, 입력 계수 1.0·0.8, 반복 3회라면 총 2,700 rollout이다. 이전 0.05 성공률은 참고하되 이번 비교에서는 같은 평가 코드/실행 프로토콜로 9개 모두 평가한다. 동일 초기 상태에서도 실행 변동이 있었던 점을 반영해 반복별 결과와 seed별 성공률을 함께 보존한다.

후속 질문은 (1) 0.05가 기본 입력의 작업 성공률에서도 유리한가, (2) 0.10이 기본 검증 MSE가 더 높아도 어두운 입력에서 이득을 보이는가, (3) 행동 MSE가 낮은 모델이 항상 높은 성공률을 보이는가이다. 새 평가를 완료하기 전에 밝기 분포를 추가 변경하거나 높은 오차 seed만 다시 학습하지 않는다. 평가 초기 상태는 이미 개발 과정에서 사용한 집합이라는 일반화 한계도 남는다.

## 7. 노션·면담 기록용 문단

밝기 증강의 분포 폭을 비교하기 위해 평균 0.9와 허용 범위 0.8~1.0, 무작위 배치를 공통으로 두고 표준편차 0.02·0.05·0.10 조건을 각각 세 학습 seed로 비교했다. 새 6개 모델의 본 학습을 완료하고 기존 0.05 모델 3개와 검증 MSE를 분석했다. epoch 50의 평균 검증 MSE는 각각 {g['sigma002']['mean_validation_mse']:.5f}, {g['sigma005']['mean_validation_mse']:.5f}, {g['sigma010']['mean_validation_mse']:.5f}로 0.05가 가장 낮았다. 다만 일부 seed에서 순위가 달라지고 마지막 epoch의 변동도 커서, 표준편차가 클수록 일관되게 나쁘다고 결론 내릴 수는 없다. 다음 단계에서는 동일한 시뮬레이터 초기 상태에서 기본 및 어두운 입력의 작업 성공률을 비교하여 분포 폭과 실제 수행 능력의 관계를 확인한다.
'''
    (out/'분산실험_본학습_결과분석.md').write_text(text,encoding='utf-8')


if __name__=='__main__':main()
