"""Fill the results blocks in the READMEs and the paper from metrics_verified.json, so no number is typed by hand.
Run: python -m gnn_extension.write_tables"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def interval(d, key='value', signed=False):
    f = '{:+.3f}' if signed else '{:.3f}'
    return f"{f.format(d[key])} ({f.format(d['ci95'][0])} to {f.format(d['ci95'][1])})"


def tables(r):
    link, market = r['link_prediction_test'], r['matching']['full_market']
    names = [('classical_formula', 'Original formula (no training)'), ('logistic_regression', 'Logistic regression'), ('mlp', 'Small neural network, no graph'),
             ('graphsage', 'GraphSAGE, 2 layers'), ('graphsage_no_messages', 'GraphSAGE with messages switched off'), ('gat', 'GAT (GATv2), 2 layers'),
             ('simulator_truth_upper_bound', "Simulator's hidden truth (upper bound)")]
    out = ['| Model | Test ROC-AUC | Test average precision | ROC-AUC minus logistic regression |', '|---|---|---|---|']
    for key, label in names:
        gap = link[key].get('minus_logistic_regression')
        out.append(f"| {label} | {interval(link[key]['roc_auc'])} | {interval(link[key]['average_precision'])} | {interval(gap['roc_auc'], signed=True) if gap else 'reference'} |")
    t = r['data']['test']
    out += ['', f"{t['pools']} unseen pools, {t['targets']:,} introductions, {t['mutual_yes']} mutual yeses (base rate {t['mutual_yes'] / t['targets']:.3f}). "
            f"Brackets are 95% intervals from resampling whole pools. Learned networks are averaged over {r['design']['training_seeds']} training seeds.", '']
    out += ['| Pair weights | Greedy matching | Edmonds\' blossom | Blossom minus blossom with original formula |', '|---|---|---|---|']
    for key, label in [('random', 'Random')] + [n for n in names if n[0] not in ('mlp', 'graphsage_no_messages')]:
        out.append(f"| {label} | {interval(market[f'greedy:{key}']['expected_mutual_yes'], 'mean')} | {interval(market[f'blossom:{key}']['expected_mutual_yes'], 'mean')} "
                   f"| {interval(market[f'blossom:{key}']['minus_blossom_classical'], 'mean', True)} |")
    out += ['', 'Expected mutual yeses per pool in the crowded what-if market, scored with the simulator\'s hidden probabilities.']
    return '\n'.join(out)


def main():
    block = tables(json.loads((HERE / 'metrics_verified.json').read_text()))
    for path in (HERE.parent / 'README.md', HERE / 'README.md', HERE.parent / 'paper' / 'PAPER.md'):
        text = path.read_text()
        new, n = re.subn(r'(<!-- gnn-results:start -->\n).*?(<!-- gnn-results:end -->)', lambda m: m[1] + block + '\n' + m[2], text, flags=re.S)
        if n != 1:
            raise SystemExit(f'{path} needs exactly one results block')
        path.write_text(new)


if __name__ == '__main__':
    main()
