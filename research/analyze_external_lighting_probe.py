"""Audit user-downloaded compatibility records and plot original policy inputs."""
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from datetime import datetime
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.analysis_dependencies'))
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def sha_bytes(value): return hashlib.sha256(value).hexdigest()


def main():
    source = Path.home() / 'Downloads/external_lighting_probe_latest.zip'
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None
        names = z.namelist()
        assert len(names) == len(set(names))
        report_name, = [n for n in names if n.endswith('/compatibility_report.json')]
        prefix = report_name.rsplit('/', 1)[0] + '/'
        r = json.loads(z.read(report_name))
        assert r['status'] == 'compatibility_passed' and len(r['cases']) == 2
        assert [c['development_case'] for c in r['cases']] == ['demo_0', 'demo_1']
        assert r['upstream_sha256'] == '542701928faf848ffc7c30eb3444ca3c5b76a6123657692b59fe35a51309643b'
        ref = json.loads((ROOT / 'brightness_order_evaluation_reference.json').read_text(encoding='utf-8'))
        assert r['checkpoint_sha256'] == ref['models']['shuffled_seed1']['sha256']
        assert Path(r['checkpoint']).name == 'model_epoch_50.pth'
        scripts = {}
        for name in ('probe_external_lighting.py', 'external_lighting_rules.py'):
            data = z.read('scripts/' + name)
            assert data == (ROOT / 'research_completion_20261120' / name).read_bytes(), 'Uploaded script differs'
            scripts[name] = sha_bytes(data)
        frames, stats = {}, []
        for index, c in enumerate(r['cases']):
            rng = random.Random(c['lighting_seed'])
            for sample in c['samples']:
                assert sample['diffuse'] == [rng.uniform(.1, .8) for _ in range(3)]
            for mode in ('native', 'external_lighting'):
                member = prefix + f'demo_{index}_{mode}.png'
                with Image.open(io.BytesIO(z.read(member))) as im:
                    assert im.mode == 'RGB' and im.size == (84, 84)
                    rgb = np.asarray(im).copy()
                assert rgb.dtype == np.uint8 and sha_bytes(rgb.tobytes()) == c['modes'][mode]['image_sha256']
                assert abs(float(rgb.mean()) - c['modes'][mode]['image_mean']) < 1e-12
                assert c['modes'][mode]['state_error'] == 0
                assert c['modes'][mode]['one_policy_step_pipeline'] == 'passed'
                action = np.asarray(c['modes'][mode]['initial_action'])
                assert action.shape == (7,) and np.isfinite(action).all()
                frames[index, mode] = rgb
            native, light = frames[index, 'native'], frames[index, 'external_lighting']
            diff = np.abs(native.astype(np.int16) - light.astype(np.int16))
            mean_abs = float(diff.mean())
            changed = float(np.any(diff > 0, axis=-1).mean())
            assert mean_abs == c['rgb_mean_absolute_difference']
            assert changed == c['rgb_changed_pixel_fraction'] and mean_abs > 0
            action_delta = np.asarray(c['modes']['external_lighting']['initial_action']) - np.asarray(c['modes']['native']['initial_action'])
            pixel08 = np.clip(np.rint(native.astype(np.float32) * .8), 0, 255).astype(np.uint8)
            stats.append(dict(case=c['development_case'], native_rgb_mean=float(native.mean()), lighting_rgb_mean=float(light.mean()),
                rgb_mean_relative_drop_percent=float(100 * (1 - light.mean() / native.mean())),
                rgb_mean_absolute_difference=mean_abs, changed_pixels=int(np.any(diff > 0, axis=-1).sum()),
                total_pixels=84*84, changed_pixel_percent=100*changed,
                native_channel_means=native.mean(axis=(0,1)).tolist(), lighting_channel_means=light.mean(axis=(0,1)).tolist(),
                difference_from_pixel08_mae=float(np.abs(light.astype(np.int16)-pixel08.astype(np.int16)).mean()),
                initial_action_max_abs_difference=float(np.abs(action_delta).max()),
                initial_action_l2_difference=float(np.linalg.norm(action_delta)),
                initial_action_change_is_not_expert_mse=True))
        assert set(names) == {report_name, *[prefix+f'demo_{i}_{mode}.png' for i in range(2) for mode in ('native','external_lighting')],
                             'scripts/probe_external_lighting.py','scripts/external_lighting_rules.py'}
        folder = ROOT / 'analysis' / prefix.rstrip('/')
        folder.mkdir(parents=True, exist_ok=True)
        artifacts = {report_name:folder/'compatibility_report.json'}
        artifacts.update({prefix+f'demo_{i}_{mode}.png':folder/f'demo_{i}_{mode}.png' for i in range(2) for mode in ('native','external_lighting')})
        for member, target in artifacts.items():
            data = z.read(member)
            if target.exists(): assert target.read_bytes() == data, 'Existing extraction differs'
            else: target.write_bytes(data)
    elapsed = (datetime.fromisoformat(r['finished_utc'])-datetime.fromisoformat(r['started_utc'])).total_seconds()
    audit = dict(status='verified_compatibility_only', source_archive=str(source),source_sha256=sha_bytes(source.read_bytes()),
        checkpoint_sha256=r['checkpoint_sha256'],script_sha256=scripts,elapsed_seconds=elapsed,
        cases=2,conditions=2,policy_forward_and_step_checks=4,stats=stats,
        independently_recomputed=['All four PNG shapes/dtypes/content hashes','RGB means/differences/changed pixel counts','Lighting RGB random draws','Initial action differences'],
        server_reported_and_guarded_by_archived_code=['Physical state restoration errors all zero','Non-image robot observations exactly equal','Finite one-step inference and simulator execution'],
        not_proven=['Task success or comparative performance','Full 400-step stability','Independent final holdout evaluation','Full external benchmark reproduction','Time-varying lighting robustness'])
    (folder/'verified_probe_analysis.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    font = FontProperties(fname='C:/Windows/Fonts/malgun.ttf')
    plt.rcParams['font.family'] = font.get_name()
    fig,axes = plt.subplots(2,2,figsize=(10.5,9))
    fig.subplots_adjust(top=.85,bottom=.11,left=.08,right=.98,hspace=.19,wspace=.10)
    for i in range(2):
        for j,mode in enumerate(('native','external_lighting')):
            ax=axes[i,j]
            ax.imshow(frames[i,mode],interpolation='nearest')
            label='기본 조명' if mode=='native' else '외부 규칙으로 변경한 조명'
            ax.set_title(f'사례 {i+1}: {label}',fontsize=15,pad=8)
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_color('#bbbbbb')
    fig.suptitle('외부 조명 호환성 검사: 실제 정책 입력',fontsize=22,y=.975,weight='bold')
    fig.text(.5,.91,'각 행은 같은 초기 물리 상태 · 기존 개발 사례 2개',ha='center',fontsize=13)
    fig.text(.5,.045,'실제 84×84 RGB 관측을 확대 표시 · 시뮬레이터 조명 설정만 변경\n호환성 확인용 초기 장면이며 작업 성공률을 보여주는 그림은 아님',ha='center',fontsize=11,color='#555555')
    fig.savefig(folder/'외부조명_실제입력_비교.png',dpi=160,facecolor='white')
    plt.close(fig)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(dict(output=str(folder),elapsed_seconds=elapsed,checks=4,stats=stats),ensure_ascii=False,indent=2))


if __name__ == '__main__':main()
