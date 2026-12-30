"""Draw the dashboard from metrics_verified.json and figure_data.json. Run: python -m gnn_extension.make_figure"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SAGE, GAT, GREY = '#0072B2', '#D55E00', '#6B6B6B'


def draw():
    result = json.loads((HERE / 'metrics_verified.json').read_text())
    data = json.loads((HERE / 'figure_data.json').read_text())
    fig = plt.figure(figsize=(13.5, 4.8), layout='constrained')
    left, middle, right = fig.subfigures(1, 3, width_ratios=[1, .95, 1.4])

    loss, auc = left.subplots(2, 1, sharex=True)
    for name, label, color, marker in (('graphsage', 'GraphSAGE', SAGE, 'o'), ('gat', 'GAT', GAT, 's')):
        c = data['curves'][name]
        x = np.arange(1, len(c['val_loss']) + 1)
        loss.plot(x, c['train_loss'], color=color, ls='--', lw=1)
        loss.plot(x, c['val_loss'], color=color, lw=1.8, marker=marker, markevery=12, ms=4, label=label)
        auc.plot(x, c['val_roc_auc'], color=color, lw=1.8, marker=marker, markevery=12, ms=4)
    loss.set(ylabel='Loss (log scale)', yscale='log')
    loss.set_yticks([.4, .5, .6], ['0.4', '0.5', '0.6'])
    loss.minorticks_off()
    loss.plot([], [], color=GREY, ls='--', lw=1, label='training')
    loss.plot([], [], color=GREY, lw=1.8, label='validation')
    loss.legend(ncols=2, fontsize=8, frameon=False)
    auc.axhline(.5, color=GREY, lw=1, ls=':')
    auc.text(60, .503, 'chance', color=GREY, fontsize=8, va='bottom')
    auc.set(xlabel='Epoch (first training seed)', ylabel='Validation ROC-AUC')
    loss.set_title('a  Both networks learn a little,\n    then stop improving', loc='left', fontsize=11)

    ax = middle.subplots()
    xy = np.array(data['projection']['xy'])
    points = ax.scatter(*xy.T, c=data['projection']['yes_share'], cmap='viridis', s=9, linewidths=0)
    ax.set(xticks=[], yticks=[], xlabel='Principal component 1', ylabel='Principal component 2')
    ax.set_title('b  GraphSAGE embeddings of test-pool\n    people show no clear groups', loc='left', fontsize=11)
    middle.colorbar(points, ax=ax, orientation='horizontal', label="Share of the person's past answers that were yes", shrink=.8)

    ax = right.subplots()
    rows = [('random', 'Random weights'), ('classical_formula', 'Original formula'), ('logistic_regression', 'Logistic regression'),
            ('graphsage', 'GraphSAGE'), ('gat', 'GAT'), ('simulator_truth_upper_bound', "Simulator's hidden truth\n(upper bound)")]
    market = result['matching']['full_market']
    for offset, solver, label, color, marker in ((-.14, 'greedy', 'Greedy', GAT, 's'), (.14, 'blossom', "Edmonds' blossom", SAGE, 'o')):
        d = [market[f'{solver}:{key}']['minus_blossom_classical'] for key, _ in rows]
        m = np.array([v['mean'] for v in d])
        low, high = np.array([v['ci95'] for v in d]).T
        ax.errorbar(m, np.arange(len(rows)) + offset, xerr=[m - low, high - m], fmt=marker, color=color, ms=5, lw=1.4, label=label)
    ax.axvline(0, color=GREY, lw=1, ls=':', zorder=0)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.invert_yaxis()
    ax.grid(axis='x', color='#E6E6E6', lw=.7)
    ax.set_axisbelow(True)
    base = market['blossom:classical_formula']['expected_mutual_yes']['mean']
    ax.set_xlabel(f'Extra expected mutual yeses per pool, \nagainst blossom with the original formula\n({base:.2f} per pool); bars are 95% intervals')
    ax.set_title('c  Blossom beats greedy, but learned weights\n    do not beat the original formula', loc='left', fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    for f in (left, middle, right):
        for a in f.axes:
            a.spines[['top', 'right']].set_visible(False)
    target = HERE / 'figures' / 'GNN_Matching_Diagnostic_Dashboard.png'
    target.parent.mkdir(exist_ok=True)
    fig.savefig(target, dpi=200)
    return target


if __name__ == '__main__':
    print(draw())
