"""Draw the loss curves and the prompt/model accuracy matrix for the report."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / 'deliverables' / 'logs'
OUT = ROOT / 'deliverables' / 'figures'
STYLES = ('direct', 'cot_generic', 'cot_prior')
LABELS = {'direct': 'Direct answer', 'cot_generic': 'Generic CoT', 'cot_prior': 'Defect-prior CoT'}
RESULTS = {
    ('Base', 'direct'): 'base-direct-262k', ('Base', 'reasoning'): 'base-reasoning',
    ('Direct', 'direct'): 'ft-direct-direct', ('Direct', 'reasoning'): 'ft-direct-reasoning',
    ('Generic CoT', 'direct'): 'ft-cot-generic-direct', ('Generic CoT', 'reasoning'): 'ft-cot-generic-reasoning',
    ('Defect-prior CoT', 'direct'): 'ft-cot-prior-direct',
    ('Defect-prior CoT', 'reasoning'): 'ft-cot-prior-reasoning',
}


def smooth(values, window=9):
    out, half = [], window // 2
    for i in range(len(values)):
        chunk = values[max(0, i - half):i + half + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def loss_figure():
    fig, ax = plt.subplots(figsize=(7, 4))
    for style in STYLES:
        log = LOGS / f'trainer_log_{style}.jsonl'
        rows = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines() if line.strip()]
        points = [(r['current_steps'], r['loss']) for r in rows if isinstance(r.get('loss'), (int, float))]
        if not points:
            continue
        steps = [p[0] for p in points]
        losses = smooth([p[1] for p in points])
        ax.plot(steps, losses, linewidth=1.8, label=LABELS[style])
    ax.set_xlabel('Optimization step')
    ax.set_ylabel('Training loss (moving average)')
    ax.set_yscale('log')
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'loss_curves.png', dpi=160)
    plt.close(fig)


def accuracy_figure():
    models = ['Base', 'Direct', 'Generic CoT', 'Defect-prior CoT']
    prompts = ['direct', 'reasoning']
    values = {}
    for model in models:
        for prompt in prompts:
            path = ROOT / 'deliverables' / 'results' / RESULTS[(model, prompt)] / 'accuracy.csv'
            rows = list(csv.DictReader(path.open(encoding='utf-8-sig')))
            values[(model, prompt)] = float(rows[-1]['Anomaly Detection'])
    width = 0.36
    x = range(len(models))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - width / 2 for i in x], [values[(m, 'direct')] for m in models], width, label='Direct prompt')
    ax.bar([i + width / 2 for i in x], [values[(m, 'reasoning')] for m in models], width,
           label='Reasoning prompt')
    for i, m in enumerate(models):
        ax.text(i - width / 2, values[(m, 'direct')] + 1, f"{values[(m, 'direct')]:.1f}", ha='center', fontsize=8)
        ax.text(i + width / 2, values[(m, 'reasoning')] + 1, f"{values[(m, 'reasoning')]:.1f}", ha='center',
                fontsize=8)
    ax.axhline(60, color='crimson', linestyle='--', linewidth=1, label='60% target')
    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_ylabel('Six-class balanced accuracy (%)')
    ax.set_ylim(0, 105)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT / 'accuracy_matrix.png', dpi=160)
    plt.close(fig)


def per_class_figure():
    name = RESULTS[('Direct', 'direct')]
    rows = list(csv.DictReader((ROOT / 'deliverables' / 'results' / name / 'accuracy.csv').open(
        encoding='utf-8-sig')))[:-1]
    labels = [r['class'] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, [float(r['Anomaly Detection']) for r in rows], color='#3b6ea5')
    for i, r in enumerate(rows):
        ax.text(float(r['Anomaly Detection']) + 1, i, f"{float(r['Anomaly Detection']):.1f}", va='center',
                fontsize=8)
    ax.set_xlim(0, 105)
    ax.set_xlabel('Balanced accuracy (%)')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'per_class_direct.png', dpi=160)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loss_figure()
    accuracy_figure()
    per_class_figure()
    print('figures written to', OUT)


if __name__ == '__main__':
    main()
