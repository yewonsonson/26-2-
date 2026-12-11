"""Plot audited success rates. Error bars show sample SD across three training seeds."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ORDER = ['noaug', 'shuffled', 'brightening', 'darkening', 'mixed', 'sigma002', 'sigma010']
LABELS = ['No augmentation', 'Shuffled 0.05', 'Brightening', 'Darkening', 'Mixed', 'Shuffled 0.02', 'Shuffled 0.10']


def draw(table, output, title, settings, sd_key):
    with (ROOT / 'results/tables' / table).open(encoding='utf-8', newline='') as f:
        rows = {(r['condition'], r['input']): r for r in csv.DictReader(f)}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(12, 5.2), layout='constrained')
    x = np.arange(len(ORDER))
    for offset, (setting, label, color) in zip([-.19, .19], settings):
        vals = [100 * float(rows[c, setting]['mean_success_rate']) for c in ORDER]
        sd = [100 * float(rows[c, setting][sd_key]) for c in ORDER]
        bars = ax.bar(x + offset, vals, .36, yerr=sd, capsize=3, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.1f}' for v in vals], padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=LABELS, ylabel='Task success (%)', ylim=(0, 115), title=title)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis='x', rotation=15)
    ax.legend(loc='upper right', frameon=False, ncol=2)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.18)
    fig.supxlabel('Mean of 3 training seeds; error bars = sample SD. Shared physical cases across models.', fontsize=9)
    dest = ROOT / 'results/figures' / output
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=170)
    plt.close(fig)
    print(dest.relative_to(ROOT))


def main():
    draw('final_lighting_summary.csv', 'final_lighting.png', 'Lift: 50 new initial states per model and lighting',
         [('native', 'Native lighting', '#3274A1'), ('external_lighting', 'Changed light diffuse', '#E69F34')], 'seed_sample_sd')
    draw('mh_summary.csv', 'mh_success.png', 'Public MH better subset: 100 initial states per model and input',
         [('native', 'Original RGB', '#3274A1'), ('dark_input', 'RGB x 0.8', '#E69F34')], 'success_seed_sample_sd')


if __name__ == '__main__':
    main()
