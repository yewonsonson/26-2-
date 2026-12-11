"""Plot coefficient schedules reconstructed from the saved experiment manifest.

Local scientific chart only. Does not modify data or start training/evaluation.
"""
from pathlib import Path
import csv
import io
import json
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.analysis_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from build_brightness_order_datasets import coefficient_orders

archive = Path('/local/user/Downloads/brightness_order_all_seeds_records.zip')
with zipfile.ZipFile(archive) as z:
    manifest = json.loads(z.read(next(n for n in z.namelist() if n.endswith('/manifest.json'))))
    diagnostics = list(csv.DictReader(io.StringIO(z.read(next(n for n in z.namelist() if n.endswith('/schedule_diagnostics.csv'))).decode())))

rng = np.random.default_rng(manifest['augmentation_seed'])
d = manifest['distribution']
rows = manifest['train_mapping']
arrays = {mode: [] for mode in manifest['modes']}
first = None
for item in rows[::manifest['replicas']]:
    orders = coefficient_orders(item['length'], manifest['replicas'], rng,
                                d['pre_truncation_mu'], d['pre_truncation_sigma'], d['lower'], d['upper'])
    if first is None:
        first = {k: v[0].copy() for k, v in orders.items()}
    for mode, values in orders.items():
        arrays[mode].append(values.reshape(-1))
for mode, values in arrays.items():
    x = np.concatenate(values)
    expected = manifest['empirical_coefficients'][mode]
    assert len(x) == expected['count']
    assert abs(float(x.mean()) - expected['mean']) < 1e-7
    assert abs(float(x.std()) - expected['std']) < 1e-7
for mode, values in first.items():
    expected = next(r for r in diagnostics if r['derived'] == rows[0]['derived'] and r['mode'] == mode)
    for name, actual in [('mean', values.mean()), ('std', values.std()), ('mean_abs_step', np.abs(np.diff(values)).mean())]:
        assert abs(float(actual) - float(expected[name])) < 1e-7
assert all(np.array_equal(np.sort(v), np.sort(first['shuffled'])) for v in first.values())

font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
font_manager.fontManager.addfont('C:/Windows/Fonts/malgunbd.ttf')
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 16})
fig, axes = plt.subplots(1, 3, figsize=(15, 6), dpi=160, sharey=True)
fig.subplots_adjust(left=.085, right=.98, bottom=.34, top=.76, wspace=.23)
fig.suptitle('같은 밝기 계수, 다른 적용 순서', fontsize=26, fontweight='bold', y=.95)
for ax, mode, title, color in zip(axes, ['shuffled', 'brightening', 'darkening'],
                                 ['무작위 순서', '점차 밝아짐', '점차 어두워짐'],
                                 ['#2563B5', '#158064', '#BD692C']):
    x = first[mode]
    ax.plot(np.arange(len(x)), x, color=color, lw=2.6)
    ax.set_title(title, fontsize=21, pad=18, fontweight='bold')
    ax.set_xlim(0, len(x)-1)
    ax.set_ylim(.795, 1.005)
    ax.set_xticks([0, len(x)-1], ['처음', '끝'])
    ax.set_yticks([.8, .9, 1.0])
    ax.set_xlabel('시연 진행', fontsize=15, labelpad=9)
    ax.grid(axis='y', color='#DDE2E8', lw=.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#8C9299')
axes[0].set_ylabel('이미지에 곱하는 밝기 계수', fontsize=16, labelpad=12)
fig.text(.5, .13, '프레임과 정답 행동의 순서는 유지하고, 밝기 계수의 순서만 바꿉니다.',
         ha='center', fontsize=18, fontweight='bold')
fig.text(.5, .055, '실험 기록의 생성 규칙·seed로 재구성한 한 시연의 예시  |  세 조건의 계수 목록은 동일',
         ha='center', fontsize=12, color='#626A73')
out = ROOT / 'analysis' / 'meeting_figures_2026-11-12'
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / '밝기계수_적용순서_설명.png', facecolor='white')
fig.savefig(out / '밝기계수_적용순서_설명.svg', facecolor='white')
(out / '그림출처.json').write_text(json.dumps({'archive': str(archive), 'source_demo': rows[0],
    'reconstruction': 'coefficient_orders with saved lengths, seed and distribution; all aggregate moments and first-demo diagnostics verified',
    'training_or_evaluation_started': False}, ensure_ascii=False, indent=2), encoding='utf-8')
print(out / '밝기계수_적용순서_설명.png')
