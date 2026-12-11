"""Read-only analysis of bounded diagnostic observations and numeric traces."""
import argparse
import csv
import hashlib
import io
import json
import math
import sys
import zipfile
from datetime import datetime
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--main-evaluation',type=Path,required=True)
    p.add_argument('--plot-dependencies',type=Path)
    args=p.parse_args()
    if args.plot_dependencies:sys.path.insert(0,str(args.plot_dependencies.resolve()))
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    ref=json.loads(args.reference.read_text(encoding='utf-8'));measurements=[];trace_data={};frame_data={};raw_hashes={};initials={}
    with zipfile.ZipFile(args.archive) as z,zipfile.ZipFile(args.main_evaluation) as old:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        prefix=next(n for n in z.namelist() if n.endswith('/manifest.json')).rsplit('/',1)[0]+'/'
        manifest=json.loads(z.read(prefix+'manifest.json'));results=json.loads(z.read(prefix+'diagnostic_results.json'))
        assert manifest['status']=='completed' and manifest['planned_episodes']==manifest['completed_episodes']==len(results)==12
        assert manifest['training_manifest_sha256']==ref['training_manifest_sha256']
        assert manifest['initial_archive_sha256']==ref['initial_archive_sha256'] and manifest['runtime']==ref['runtime']
        assert manifest['reference_sha256']==hashlib.sha256(args.reference.read_bytes()).hexdigest()
        for label,model in manifest['models'].items():assert model['sha256']==ref['models'][label]['sha256']
        labels=('shuffled_seed2','brightening_seed2','darkening_seed2');cases=('demo_0','demo_3')
        expected={(m,c,f) for m in labels for c in cases for f in (1.,.8)}
        keys=[(r['model'],r['case_id'],r['factor']) for r in results]
        assert len(keys)==len(set(keys))==12 and set(keys)==expected
        assert keys==[(r['model'],r['case_id'],r['factor']) for r in manifest['plan']]
        old_prefix=next(n for n in old.namelist() if n.endswith('/episode_results.csv')).rsplit('/',1)[0]+'/'
        old_rows=list(csv.DictReader(io.StringIO(old.read(old_prefix+'episode_results.csv').decode('utf-8-sig'))))
        for r in results:
            assert r['archive_index']=={'demo_0':0,'demo_3':3}[r['case_id']]
            assert r['state_restore_max_abs_error']==0 and r['input_transform_checks']==r['steps']
            assert r['initial_rgb_max_channel_difference']<=1 and r['initial_rgb_changed_fraction']<=.001
            raw_hashes.setdefault(r['case_id'],set()).add(r['raw_initial_observation_sha256'])
            records=list(csv.DictReader(io.StringIO(z.read(prefix+r['trace_folder']+'/trace.csv').decode('utf-8-sig'))))
            assert len(records)==r['steps']+1
            assert [int(x['step']) for x in records]==list(range(r['steps']+1))
            assert all(x['event']=='pre_action' for x in records[:-1]) and records[-1]['event']=='terminal_observation'
            assert all(x[f'action_{i}']=='' for x in records[-1:] for i in range(7))
            for x in records:
                assert all(math.isfinite(float(v)) for k,v in x.items() if k not in ('event','success') and v!='')
            key=(r['model'],r['case_id'],r['factor'])
            with np.load(io.BytesIO(z.read(prefix+r['trace_folder']+'/native_observations.npz'))) as native:
                frames=native['images'];assert frames.shape==(len(records),84,84,3) and frames.dtype==np.uint8
                assert np.array_equal(native['steps'],np.arange(len(records)))
                assert np.array_equal(native['terminal'],np.arange(len(records))==len(records)-1)
            frame_data[key]=frames;initials[key]=frames[0];trace_data[key]=records
            h=np.array([float(x['cube_center_above_table']) for x in records]);d=np.array([float(x['eef_cube_distance']) for x in records])
            commands=np.array([float(x['action_6']) for x in records[:-1]])
            assert int(h[-1]>.04)==r['success']==int(records[-1]['success']=='True')
            assert all(x['success']=='False' for x in records[:-1])
            assert abs(min(d)-r['min_eef_cube_distance'])<1e-12
            assert abs(h[-1]-r['final_cube_center_above_table'])<1e-12
            if not r['success']:assert r['steps']==400 and max(h)<=.04
            close_steps=np.flatnonzero(commands>0)
            firstclose=int(close_steps[0]) if len(close_steps) else None
            old_outcomes=[int(x['success']) for x in old_rows if (x['model'],x['case_id'],float(x['factor']))==key]
            assert len(old_outcomes)==3
            cube0=np.array([float(records[0][f'cube_{a}']) for a in 'xyz']);cubef=np.array([float(records[-1][f'cube_{a}']) for a in 'xyz'])
            m=dict(model=r['model'],case_id=r['case_id'],factor=r['factor'],success=r['success'],steps=r['steps'],
                   archive_index=r['archive_index'],episode_seed=2001+r['archive_index'],
                   min_eef_cube_distance_cm=float(min(d)*100),min_distance_step=int(np.argmin(d)),final_distance_cm=float(d[-1]*100),
                   max_cube_center_above_table_cm=float(max(h)*100),final_cube_center_above_table_cm=float(h[-1]*100),
                   cube_xy_displacement_cm=float(np.linalg.norm(cubef[:2]-cube0[:2])*100),
                   first_gripper_command=float(commands[0]),min_gripper_command=float(min(commands)),max_gripper_command=float(max(commands)),
                   closing_command_steps=int((commands>0).sum()),opening_command_steps=int((commands<0).sum()),first_closing_step=firstclose,
                   distance_at_first_closing_cm=None if firstclose is None else float(d[firstclose]*100),
                   matches_all_previous_outcomes=all(x==r['success'] for x in old_outcomes),trace_folder=r['trace_folder'])
            measurements.append(m)
        assert all(len(v)==1 for v in raw_hashes.values())
        for case in cases:
            base=initials[('shuffled_seed2',case,1.)]
            for label in labels:
                assert np.array_equal(base,initials[(label,case,1.)])
                assert np.array_equal(np.clip(np.rint(base.astype(np.float32)*.8),0,255).astype(np.uint8),initials[(label,case,.8)])
        # Extract two focused source GIFs for convenient review; do not re-render them.
        for label in ('shuffled_seed2','darkening_seed2'):
            r=next(x for x in results if (x['model'],x['case_id'],x['factor'])==(label,'demo_3',1.))
            (out/f'{label}_demo3_clean.gif').write_bytes(z.read(prefix+r['trace_folder']+'/policy_observations.gif'))
    duration=(datetime.fromisoformat(manifest['finished_utc'])-datetime.fromisoformat(manifest['started_utc'])).total_seconds()
    audit=dict(source_zip=str(args.archive.resolve()),source_zip_sha256=hashlib.sha256(args.archive.read_bytes()).hexdigest(),
               status='completed',episodes=12,qualitative_only=True,successes_by_model={m:sum(r['success'] for r in measurements if r['model']==m) for m in labels},
               duration_seconds=duration,all_previous_outcome_labels_match=all(r['matches_all_previous_outcomes'] for r in measurements),
               native_observation_records=sum(len(v) for v in trace_data.values()),measurements=measurements,
               interpretation_limits=['Outcome-selected two cases, training seed 2 only; not a new success-rate estimate',
                                      'EEF reference point to cube center distance is not finger contact or grasp state',
                                      'No contact/grasp sensor recorded; no claim of confirmed grasp failure cause',
                                      'Brightness-stage shortcut is a hypothesis, not identified training mechanism',
                                      'Previous 2700 results are not changed or augmented'])
    (out/'verified_diagnostic_analysis.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'diagnostic_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(measurements[0]));writer.writeheader();writer.writerows(measurements)
    colors=dict(shuffled_seed2='#2563eb',brightening_seed2='#d97706',darkening_seed2='#7c3aed')
    # A focused trace figure on the same example; no interpolation or extra rollouts.
    fig,axs=plt.subplots(3,2,figsize=(12,9),sharex='col',constrained_layout=True)
    for col,factor in enumerate((1.,.8)):
        for label in labels:
            rows=trace_data[(label,'demo_3',factor)];steps=[int(x['step']) for x in rows]
            axs[0,col].plot(steps,[100*float(x['eef_cube_distance']) for x in rows],color=colors[label],label=label.replace('_seed2',''))
            axs[1,col].plot(steps[:-1],[float(x['action_6']) for x in rows[:-1]],color=colors[label])
            axs[2,col].plot(steps,[100*float(x['cube_center_above_table']) for x in rows],color=colors[label])
        axs[0,col].set_title(f'demo_3 / factor {factor} / training seed 2')
        axs[0,col].legend(fontsize=8);axs[1,col].axhline(0,color='gray',lw=.7)
        axs[2,col].axhline(4.,color='black',ls='--',lw=1,label='Lift success threshold')
        axs[2,col].set_xlabel('Control step (20 Hz)');axs[2,col].set_ylim(1.5,5.3)
        axs[0,col].set_ylabel('EEF to cube center (cm)');axs[1,col].set_ylabel('Gripper command\nnegative=open / positive=close')
        axs[2,col].set_ylabel('Cube center above table (cm)')
        for ax in axs[:,col]:ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Bounded diagnostic traces, not new performance estimates\nBlue traces stop at successful episode end; other traces continue to step 400',fontsize=12)
    fig.savefig(out/'demo3_motion_and_gripper_traces.png',dpi=160);fig.savefig(out/'demo3_motion_and_gripper_traces.svg');plt.close(fig)
    for case in cases:
        fig,axs=plt.subplots(6,4,figsize=(9,12),constrained_layout=True)
        for i,(label,factor) in enumerate(( (l,f) for l in labels for f in (1.,.8) )):
            images=frame_data[(label,case,factor)]
            for j,step in enumerate((0,20,40,len(images)-1)):
                ax=axs[i,j];ax.imshow(images[step],interpolation='nearest');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'step {step}',fontsize=9)
                if j==0:ax.set_ylabel(f'{label.replace("_seed2", "")}\nfactor {factor}',fontsize=10)
        fig.suptitle(f'{case} / training seed 2 / same start state\nActual 84x84 observations enlarged; final column is episode end',fontsize=12)
        fig.savefig(out/f'{case}_observation_contact_sheet.png',dpi=150);plt.close(fig)
    lines=['# 12회 실패 진단 결과 — 관찰과 해석','','실험·분석일 2026-11-11 (한국 시간). 실제 추가 GPU 실행 없이 다운로드한 관측 배열·CSV·완료 기록을 분석했다.','',
           '## 1. 목적과 범위','','기존 seed 2의 무작위·밝아짐·어두워짐 모델을 demo_0·demo_3에서 기본 1.0·어두움 0.8로 각 1회 실행했다. 총 12회이며 재학습하지 않았다. 기존 결과를 보고 성공/실패 차이가 잘 드러나는 두 사례를 선택한 정성 진단이다. 일반 성공률의 추가 추정이나 기존 2,700회 결과의 교체·합산으로 사용하지 않는다.','',
           '## 2. 기록 검증','',
           f'- 12회 계획과 결과가 일치하고 정상 완료되었다. 진단 및 기록 시간 약 {duration:.1f}초다.',
           '- 기존 모델/학습 manifest/초기 archive의 신원이 고정 참조와 일치한다. archive 인덱스 0·3을 유지하여 평가 seed도 2001·2004였다.',
           '- 물리 상태 복원 오차는 모두 0, 초기 RGB는 이 12회에서 모두 정확히 일치했다. 같은 사례의 기본/0.8 초기 입력은 정확한 계수 변환 관계였다.',
           f'- 모든 CSV와 NPZ의 step·event·프레임 수가 맞았고 총 {audit["native_observation_records"]}개 관측을 확인했다. 각 실행의 마지막 1개는 최종 행동 후 terminal 관측으로, 추가 정책 행동에 사용되지 않았다.',
           '- 성공/실패 표시는 선정한 기존 평가 결과와 12회 모두 일치했다. 이것이 모든 궤적의 결정적 재현성을 입증한 것은 아니다.',
           '- 실제 simulator 상태를 읽었고 추가 render 없이 이미 생성된 관측을 저장했다. 모델 입력에 블록 정답 위치를 추가하지 않았다.','',
           '## 3. 12회 결과와 핵심 수치','',
           '| 모델 | 사례 | 밝기 | 성공 | step | 최소 손끝–블록 중심 거리(cm) | 첫 그리퍼 명령 | 닫기 명령 step 수 |','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in measurements:
        lines.append(f'| {r["model"]} | {r["case_id"]} | {r["factor"]} | {r["success"]} | {r["steps"]} | {r["min_eef_cube_distance_cm"]:.2f} | {r["first_gripper_command"]:+.3f} | {r["closing_command_steps"]}/{r["steps"]} |')
    lines+=['','거리는 손끝 관측 기준점과 블록 중심 사이의 3D 거리이며, 손가락 접촉·실제 파지 판정이 아니다. 그리퍼 명령은 공식 PandaGripper의 부호 규칙에 따라 음수=열기, 양수=닫기로 읽었다. 관절 위치의 변화와 명령 자체도 구분한다.','',
            '## 4. 무작위 모델: 접근·닫기·성공 높이 도달','','두 사례·두 밝기에서 모두 성공했고 46~54 step(약 2.3~2.7초의 시뮬레이션 시간)에 종료했다. 닫기 명령은 step 34~40에서 처음 나타났고, 블록 중심은 테이블 위 약 4.35~4.88cm에 도달했다. 이는 공식 4cm 성공 높이선을 넘은 것이며 블록을 4cm만큼 이동시켰다는 뜻은 아니다.','',
            '## 5. 어두워짐 모델: 밝기에 따라 서로 다른 실패 양상','','기본 밝기에서는 demo_0·demo_3에서 손끝이 블록 중심에 최소 약 1.45cm·0.59cm까지 가까워졌지만, 각 400 step의 그리퍼 명령은 모두 음수였다. 그리퍼 열기 방향을 계속 출력했고 성공 높이에 도달하지 못했다. 손가락 접촉 정보가 없으므로 정확한 파지 상태까지 확정하지는 않는다.',
            '0.8배 입력에서는 같은 두 출발 상태에서 첫 명령부터 양수(+0.988·+0.990)였다. 그러나 손끝–블록 중심의 최소 거리는 약 19.48cm·19.94cm로 시작 시점 부근에서 더 가까워지지 않았고, 접근 대신 멀어지는 움직임이 나타났다. 2D 화면에서 겹쳐 보이는 장면도 있어 공간적 접근 여부는 3D 기록과 함께 읽어야 한다.','',
            '## 6. 밝아짐 모델: 접근 실패와 접근 후 미완료가 함께 관찰됨','','demo_3의 기본 밝기에서는 최소 거리가 시작 때 약 19.94cm였고, 이후 멀어져 최종 약 89cm가 되었다. 이 경우는 블록에 접근하지 못한 양상이다. demo_0 기본 밝기에서는 2.56cm까지 접근했지만 최종 약 86cm로 멀어지고 성공하지 못했다.',
            '어두운 입력에서는 demo_0·demo_3에서 최소 거리 약 3.96cm·1.24cm까지 접근했다. 블록 XY 위치 변화도 약 9.2cm·4.0cm로 관찰됐지만 성공 높이에는 도달하지 못했다. 이 정보만으로 실제 파지 실패·밀림의 구체적 접촉 원인이나 잘못된 행동 시점을 확정하지 않는다.','',
            '## 7. 중요한 단서: 밝기를 작업 단계 신호로 사용했을 가능성','','어두워짐 seed 2는 같은 물리 상태에서 화면 계수만 1.0→0.8로 바뀌자 두 사례 모두 첫 그리퍼 명령이 열기→닫기로 바뀌었다. 반면 무작위 모델은 두 밝기 모두 열기로 시작했고 이후 접근하면서 닫기 명령을 냈다. 이는 현재 모델의 밝기 민감성을 보여주는 관찰이다.',
            '가능한 설명은 단조 증강에서 밝기와 시연 진행 단계가 연결되어, 모델이 밝기를 동작 단계의 단서로 이용했을 수 있다는 것이다. 예를 들어 시연 초반 열기·후반 닫기가 흔하다면, 어두워지는 증강은 밝음=초반·어두움=후반이라는 관계를 만들 수 있다. 그러나 실제 정답 시연의 단계/그리퍼 행동과 계수의 관계는 이번 진단에서 측정하지 않았으므로 학습 메커니즘이나 실패 원인이 확정됐다고 쓰지 않는다. RNN 이력 의존성·내부 정규화 등의 다른 가능성도 분리하지 않았다.','',
            '## 8. 방향 혼합 실험과의 연결','','이번 기록에는 로딩 실패·NaN 행동·초기 상태 복원 오류·관측 누락 때문에 0%가 된 증거는 없다. 유한한 행동을 출력하며 서로 다른 실패 움직임이 나타났다. 따라서 실패 seed를 성공할 때까지 다시 학습하기보다, 계획한 새 방향 혼합 조건으로 진행할 근거가 있다.','방향 혼합은 같은 원본 시연에 두 방향을 모두 포함시켜 데이터 전체에서 방향/단계의 일관된 결합을 완화할 가능성을 시험하는 후보 조건이다. 개별 시연에서는 단조 변화가 남으므로 밝기–단계 의존성이 완전히 제거된다고 보장하지 않는다. 성능 개선 여부는 새 학습 후 무작위 기준과의 직접 평가로 확인해야 한다.','',
            '![demo_3 추적 그래프](demo3_motion_and_gripper_traces.png)','',
            '그림 설명: 왼쪽은 기본 밝기, 오른쪽은 0.8배 입력. 위는 3D 손끝–블록 중심 거리, 가운데는 그리퍼 명령, 아래는 블록 중심 높이와 성공 높이선이다. 성공한 무작위 모델의 선은 약 50 step에서 끝나고 실패 모델은 400 step까지 이어진다.','',
            '## 9. 노션용 기록','','기존 seed 2의 세 정책을 공통 사례 demo_0·demo_3에서 기본 및 0.8배 입력으로 각 1회 실행하여 12회 정성 진단을 완료하였다. 무작위 모델은 네 실행 모두 46~54 step에 성공했고 밝아짐·어두워짐 모델은 모두 실패하였다. 어두워짐 모델은 기본 밝기에서 블록 부근에 접근했지만 400 step 동안 열기 명령만 출력했으며, 어두운 입력에서는 첫 행동부터 닫기 명령을 내고 블록에 가까워지지 못했다. 밝아짐 모델에서는 접근하지 못하거나 접근 후에도 들기를 완료하지 못하는 양상이 관찰되었다. 밝기에 따라 초기 그리퍼 동작이 달라지는 현상은 밝기와 작업 단계의 연관성을 학습했을 가능성을 보여주는 단서이나, 원인은 아직 확정하지 않았다. 진단은 결과를 보고 선정한 두 사례에 한정되며 기존 2,700회 성능 수치는 변경하지 않는다.','',
            '## 증빙과 한계','',f'원본: `{args.archive.resolve()}`',f'SHA-256: `{audit["source_zip_sha256"]}`',
            'diagnostic_metrics.csv는 12회 요약, verified_diagnostic_analysis.json은 수치와 검증 범위, demo_0/demo_3_observation_contact_sheet.png는 원본 관측 발췌다. 두 source GIF도 저장했다.',
            '그리퍼 부호 규칙 출처: https://github.com/ARISE-Initiative/robosuite/blob/v1.5.1/robosuite/models/grippers/panda_gripper.py']
    (out/'12회실패진단_분석과연구일지_2026-11-11.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8');print(json.dumps(dict(episodes=12,successes=audit['successes_by_model'],observations=audit['native_observation_records'],output=str(out.resolve())),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
