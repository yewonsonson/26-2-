"""Illustrate planned truncated-normal coefficient distributions; no experiment runs."""
from pathlib import Path
import json
import math
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '.analysis_dependencies'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_manager.fontManager.addfont('C:/Windows/Fonts/malgun.ttf')
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 13})
mu, lower, upper = .9, .8, 1.
x = np.linspace(lower, upper, 1001)
fig, ax = plt.subplots(figsize=(11, 5.2), dpi=170)
fig.subplots_adjust(left=.09, right=.97, bottom=.31, top=.83)
records = []
for sigma, color in zip([.02, .05, .10], ['#2466B2', '#D47A16', '#18816D']):
    a = (upper-mu)/sigma
    mass = math.erf(a/math.sqrt(2))
    density = np.exp(-.5*((x-mu)/sigma)**2)/(sigma*math.sqrt(2*math.pi)*mass)
    actual_std = sigma*math.sqrt(1-2*a*math.exp(-a*a/2)/math.sqrt(2*math.pi)/mass)
    ax.plot(x, density, color=color, lw=3, label=f'설정 σ = {sigma:.2f}')
    records.append({'pre_truncation_sigma': sigma, 'pre_truncation_variance': sigma**2,
                    'theoretical_truncated_mean': mu, 'theoretical_truncated_std': actual_std})
ax.axvline(mu, color='#9299A1', ls='--', lw=1)
ax.set_xlim(lower, upper)
ax.set_ylim(bottom=0)
ax.set_xticks([.8, .85, .9, .95, 1.])
ax.set_xlabel('이미지에 곱할 밝기 계수 c', labelpad=10)
ax.set_ylabel('확률밀도', labelpad=10)
ax.set_title('같은 평균·범위에서, 밝기 계수의 퍼짐을 비교', fontsize=20, pad=18)
ax.legend(frameon=False)
ax.grid(axis='y', alpha=.18)
ax.spines[['top', 'right']].set_visible(False)
fig.text(.5, .105, '세 조건 모두 평균 0.9 · 허용 범위 0.8~1.0 · 곡선 아래 면적 1', ha='center', fontsize=13)
fig.text(.5, .035, '실험 설계의 이론적 분포입니다. 실제 생성 데이터나 학습 결과가 아닙니다.',
         ha='center', fontsize=11, color='#69717A')
out = ROOT/'analysis'/'variance_design_2026-11-18'
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out/'밝기계수_표준편차_설계설명.png', facecolor='white')
fig.savefig(out/'밝기계수_표준편차_설계설명.svg', facecolor='white')
(out/'theoretical_distributions.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
print(json.dumps(records))
