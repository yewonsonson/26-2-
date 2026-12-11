"""Plot archived diagnostic observations without altering their pixel values."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.analysis_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

archive = Path.home() / 'Downloads' / 'order_diagnostic12_latest.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == '6e737ddc3f07cfff79163f81a57eff1d05cc2e38084d62c4bb6cf12c99745b66'
out = ROOT / 'analysis' / 'meeting_figures_2026-11-19'
out.mkdir(parents=True, exist_ok=True)
font = FontProperties(fname='C:/Windows/Fonts/malgun.ttf')
plt.rcParams['font.family'] = font.get_name()
plt.rcParams['axes.unicode_minus'] = False
fig, axes = plt.subplots(2, 4, figsize=(12.8, 7.2))
fig.subplots_adjust(left=.145, right=.99, top=.84, bottom=.13, wspace=.055, hspace=.25)
evidence = []
with zipfile.ZipFile(archive) as z:
    prefix = next(n for n in z.namelist() if n.endswith('/manifest.json')).rsplit('/', 1)[0] + '/'
    records = json.loads(z.read(prefix + 'diagnostic_results.json'))
    for row, (model, label, outcome) in enumerate([
        ('shuffled_seed2', '무작위 배치 학습\n성공', 1),
        ('darkening_seed2', '점차 어두워짐 학습\n실패', 0),
    ]):
        record = next(r for r in records if r['model'] == model and r['case_id'] == 'demo_0' and r['factor'] == .8)
        assert record['success'] == outcome
        member = prefix + record['trace_folder'] + '/native_observations.npz'
        with np.load(io.BytesIO(z.read(member))) as data:
            frames = data['images'].copy()
            assert frames.dtype == np.uint8 and frames.shape == (record['steps'] + 1, 84, 84, 3)
        selected = [0, 20, 40, record['steps']]
        for col, step in enumerate(selected):
            ax = axes[row, col]
            ax.imshow(frames[step], interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            title = f'{step} step' + (' (종료)' if col == 3 else '')
            ax.set_title(title, fontsize=13, pad=8)
            for spine in ax.spines.values():
                spine.set_color('#c5c5c5')
            if col == 0:
                ax.set_ylabel(label, rotation=0, ha='right', va='center', labelpad=12, fontsize=13)
        evidence.append(dict(model=model, case_id='demo_0', factor=.8, success=outcome, selected_steps=selected, source=member))
fig.suptitle('어두운 입력에서의 Lift 작업 수행 사례', fontsize=21, y=.97, weight='bold')
fig.text(.56, .895, '같은 초기 상태 · 학습 seed 2 · 평가 입력 밝기 계수 0.8 고정', ha='center', fontsize=13)
fig.text(.55, .065, '실제 84×84 관측 이미지 확대 · 마지막 열은 각 실행의 종료 시점\n선택한 개별 사례이며, 전체 성공률이나 실패 원인을 대표하지 않음', ha='center', va='center', fontsize=11, color='#555555')
target = out / '어두운입력_실제시뮬레이션_성공실패사례.png'
fig.savefig(target, dpi=180, facecolor='white')
plt.close(fig)
(out / '어두운입력_사례그림_출처.json').write_text(json.dumps(dict(archive=str(archive), records=evidence, pixels='original archived observations; nearest-neighbor display only'), ensure_ascii=False, indent=2), encoding='utf-8')
print(target)
