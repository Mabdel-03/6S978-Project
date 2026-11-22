"""Plot all predeclared edits and fixed controls against their matched reference."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
items = [('Original', 'runs/baseline_dev/dev_metrics.json', 'original')]
for number, label in ((1, 'Centering'), (2, 'Gene ablation'), (3, 'Contrast span')):
    for random in (False, True):
        items.append((label + (' random' if random else ''),
                      f'runs/attempt{number}/' + ('random_' if random else '') + 'dev_metrics.json',
                      'control' if random else 'analytical'))
metrics = [('intact_accuracy', 'Intact accuracy (%)'),
           ('minority_accuracy', 'Minority accuracy (%)'),
           ('intact_minus_shuffled', 'Intact minus shuffled (pp)')]
fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
colors = {'original': '#333333', 'analytical': '#0072B2', 'control': '#D55E00'}
rows = []
for y, (label, filename, role) in enumerate(items):
    data = json.loads((ROOT / filename).read_text())
    for ax, (key, title) in zip(axes, metrics):
        value = 100 * data['overall'][key]
        low, high = [100 * v for v in data['bootstrap_95'][key]]
        ax.errorbar(value, y, xerr=[[max(0, value-low)], [max(0, high-value)]],
                    fmt='s' if role == 'control' else 'o', color=colors[role], capsize=3)
        ax.set_xlabel(title)
        rows.append({'model': label, 'role': role, 'metric': key, 'value': value,
                     'ci_low': low, 'ci_high': high, 'units': 'percentage points'})
for ax in axes:
    ax.set_yticks(range(len(items)), [item[0] for item in items])
    ax.grid(axis='x', alpha=.2)
    ax.axvline(0, color='#999999', lw=.7)
axes[0].invert_yaxis()
axes[0].set_xlim(-3, 103)
axes[1].set_xlim(-3, 103)
fig.suptitle('Dev results: no analytical edit improved both selection metrics')
fig.text(.5, .025,
         '96 queries, 37 genomes; minority n=22. Bars: 95% genome bootstrap, 5,000 draws.\n'
         'Blue circles: analytical edits. Orange squares: single fixed random controls, never promoted.',
         ha='center', fontsize=9)
fig.tight_layout(rect=(0, .10, 1, .95))
prefix = ROOT / 'figures/dev_edit_results'
for suffix in ('.svg', '.png'):
    fig.savefig(prefix.with_suffix(suffix), dpi=180)
with prefix.with_suffix('.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Saved {prefix}.svg, .png and .csv')
