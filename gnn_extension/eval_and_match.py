"""Run the whole experiment and write metrics_verified.json. Run: python -m gnn_extension.eval_and_match

Models are chosen on validation pools. Test pools are scored once, at the end.
"""
import json
import platform
import random
import time
from pathlib import Path

import networkx as nx
import numpy as np
import sklearn
import torch
import torch_geometric
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .build_pyg_graph import build_graph, pair_features
from .spectral_diagnostics import smoothing, spectrum
from .train import Scaler, fit, merge, predict_logits, sampled_pairs, tune, without_edges
from .worlds import CUTOFF, SPLIT_SEEDS, full_market, load_split, public_world, true_probability
from kit import SOFT, Simulator, generate
from src.decision.allocator import max_weight_matching_heuristic
from src.models.dyadic_model import estimate_expected_msmi

HERE = Path(__file__).resolve().parent
SEEDS = range(5)
RESAMPLES = 1000


def weighted_metrics(y, score, weights):
    """ROC-AUC and average precision for many row weightings at once (one per row of `weights`).
    Ties are grouped, so the values equal scikit-learn's with sample_weight."""
    order = np.argsort(-score, kind='stable')
    y, score, weights = y[order], score[order], weights[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(score)) + 1]
    positive = np.add.reduceat(weights * y, starts, axis=1)
    negative = np.add.reduceat(weights * (1 - y), starts, axis=1)
    tp, fp = positive.cumsum(1), negative.cumsum(1)
    auc = (negative * (tp - positive / 2)).sum(1) / (tp[:, -1] * fp[:, -1])
    ap = (positive * tp / np.maximum(tp + fp, 1e-12)).sum(1) / tp[:, -1]
    return {'roc_auc': auc, 'average_precision': ap}


def pool_bootstrap(y, scores, pool, reference=None):
    """95% interval from resampling whole pools. `scores` has one entry per training seed.
    With `reference`, the interval is for the difference (paired on the same resamples)."""
    rng = np.random.default_rng(0)
    groups = np.unique(pool)
    picks = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=RESAMPLES)
    weights = np.vstack([np.ones(len(y)), picks[:, np.searchsorted(groups, pool)]]).astype(float)

    def average(versions):
        runs = [weighted_metrics(y, np.asarray(v, dtype=float), weights) for v in versions]
        return {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
    values, base = average(scores), average(reference) if reference is not None else None
    out = {}
    for k, v in values.items():
        v = v - base[k] if base else v
        out[k] = {'value': float(v[0]), 'ci95': [float(q) for q in np.percentile(v[1:], [2.5, 97.5])]}
    return out


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(0)
    draws = values[rng.integers(len(values), size=(RESAMPLES, len(values)))].mean(1)
    return {'mean': float(values.mean()), 'ci95': [float(v) for v in np.percentile(draws, [2.5, 97.5])]}


def greedy(edges):
    pairs, used = [], set()
    for _, a, b in sorted(edges, reverse=True):
        if a not in used and b not in used:
            pairs.append((a, b))
            used.update((a, b))
    return pairs


def blossom(edges):
    """The repository's own solver and settings: +1000 per edge and maximum cardinality."""
    return max_weight_matching_heuristic([(1000 + w, a, b) for w, a, b in edges]) if edges else []


def blossom_weight_only(edges):
    graph = nx.Graph()
    graph.add_weighted_edges_from([(a, b, w) for w, a, b in edges])
    return nx.max_weight_matching(graph)


def main():
    started = time.time()
    torch.set_num_threads(4)
    worlds = {s: load_split(s) for s in SPLIT_SEEDS}
    graphs = {s: [build_graph(w) for w in ws] for s, ws in worlds.items()}
    scale = Scaler(merge(graphs['train']))
    train, val, test = (scale(merge(graphs[s])) for s in ('train', 'val', 'test'))
    public = [public_world(f'public_{i:02d}') for i in range(1, 11)]
    public_batch = scale(merge([build_graph(w) for w in public]))
    y = test.y.numpy().astype(int)
    pool = np.repeat(np.arange(len(graphs['test'])), [len(g.y) for g in graphs['test']])
    history_from = 2 * len(SOFT) + 1

    # ---- fit -------------------------------------------------------------------------------
    models, scorers, chosen = {}, {}, {}
    probability = lambda m: (lambda b: torch.sigmoid(predict_logits(m, b)).numpy())

    def logistic(columns):
        x = lambda b: b.pair_attr.numpy()[:, columns]
        fits = {alpha: LogisticRegression(alpha=alpha, max_iter=5000).fit(x(train), train.y) for alpha in (1, 10, 100, 1000)}
        best = min(fits, key=lambda a: log_loss(val.y, fits[a].predict_proba(x(val))[:, 1]))
        return best, [lambda b: fits[best].predict_proba(x(b))[:, 1]]

    everything = np.arange(train.pair_attr.size(1))
    chosen['logistic_regression'], scorers['logistic_regression'] = logistic(everything)
    chosen['logistic_no_history'], scorers['logistic_no_history'] = logistic(everything[:history_from])
    curves = {}
    for name, kind, edges in (('mlp', 'mlp', True), ('graphsage', 'sage', True), ('gat', 'gat', True),
                              ('graphsage_no_messages', 'sage', False)):
        view = (lambda b: b) if edges else without_edges
        chosen[name] = tune(kind, view(train), view(val))
        runs = [fit(kind, view(train), view(val), s, **chosen[name]) for s in SEEDS]
        models[name] = [r[0] for r in runs]
        scorers[name] = [lambda b, m=m, view=view: probability(m)(view(b)) for m in models[name]]
        if name in ('graphsage', 'gat'):
            curves[name] = {'train_loss': [h[0] for h in runs[0][2]], 'val_loss': [h[1] for h in runs[0][2]],
                            'val_roc_auc': [float(roc_auc_score(val.y, h[2])) for h in runs[0][2]]}
        print(name, chosen[name], round(time.time() - started), 's', flush=True)

    # ---- what random negatives would have shown ---------------------------------------------
    def with_random_negatives(split, seed):
        out = []
        for n, (g, w) in enumerate(zip(graphs[split], worlds[split])):
            positive = g.pair_index[:, g.y == 1]
            if positive.size(1) == 0:
                continue
            negative = sampled_pairs(g, positive.size(1), seed * 1000 + n)
            g2 = g.clone()
            g2.pair_index = torch.cat([positive, negative], 1)
            counts = np.expm1(g.x.numpy()[:, -6:]).round()
            g2.pair_attr = torch.tensor(pair_features(w['state'], counts, g2.pair_index.t().tolist()), dtype=torch.float32)
            g2.y = torch.cat([torch.ones(positive.size(1)), torch.zeros(negative.size(1))])
            out.append(g2)
        return scale(merge(out))

    bank = [with_random_negatives('train', s) for s in range(1, 31)]
    easy_val, easy_test = with_random_negatives('val', 91), with_random_negatives('test', 92)
    random_runs = [fit('sage', bank[0], easy_val, s, **chosen['graphsage'], resample=lambda e: bank[e % len(bank)])[0] for s in SEEDS]
    scorers['graphsage_random_negatives'] = [probability(m) for m in random_runs]
    print('random negatives', round(time.time() - started), 's', flush=True)

    # ---- score unseen pools -------------------------------------------------------------------
    scores = {k: [f(test) for f in fs] for k, fs in scorers.items()}
    public_scores = {k: [f(public_batch) for f in fs] for k, fs in scorers.items()}

    def by_pair(ws, function):
        out = []
        for w in ws:
            lookup = {m['member_id']: m for m in w['state']['members']}
            out += [function(w, lookup, a, b) for a, b, _ in w['targets']]
        return [np.array(out)]

    classical = lambda w, lookup, a, b: estimate_expected_msmi(lookup[a], lookup[b])
    scores['classical_formula'] = by_pair(worlds['test'], classical)
    public_scores['classical_formula'] = by_pair(public, classical)
    hidden = {}

    def oracle(w, lookup, a, b):
        if w['seed'] not in hidden:
            hidden[w['seed']] = Simulator(generate(w['seed'], 200, f"gnn_{w['seed']}"))
        return true_probability(hidden[w['seed']], a, b)
    scores['simulator_truth_upper_bound'] = by_pair(worlds['test'], oracle)

    link = {}
    for name, s in scores.items():
        link[name] = pool_bootstrap(y, s, pool)
        link[name]['seed_std_roc_auc'] = float(np.std([roc_auc_score(y, v) for v in s]))
        if name not in ('classical_formula', 'graphsage_random_negatives'):
            link[name]['log_loss'] = float(np.mean([log_loss(y, v) for v in s]))
            link[name]['brier'] = float(np.mean([brier_score_loss(y, v) for v in s]))
        if name != 'logistic_regression':
            link[name]['minus_logistic_regression'] = pool_bootstrap(y, s, pool, scores['logistic_regression'])
    messages = pool_bootstrap(y, scores['graphsage'], pool, scores['graphsage_no_messages'])
    public_y = public_batch.y.numpy().astype(int)
    public_pool = np.repeat(np.arange(10), [len(w['targets']) for w in public])
    public_link = {k: pool_bootstrap(public_y, s, public_pool) for k, s in public_scores.items()}
    easy_y = easy_test.y.numpy()
    random_negative_study = {
        'auc_against_random_pairs': float(np.mean([roc_auc_score(easy_y, probability(m)(easy_test)) for m in random_runs])),
        'auc_against_real_failures_same_models': link['graphsage_random_negatives']['roc_auc'],
        'test_pairs_random': int(len(easy_y))}
    print('scored', round(time.time() - started), 's', flush=True)

    # ---- matching ------------------------------------------------------------------------------
    matching, sizes = {}, {}
    pairs_for = {'day30': [w['candidates']['day30'] for w in worlds['test']],
                 'full_market': [full_market(w) for w in worlds['test']]}
    for scenario, candidate_lists in pairs_for.items():
        used = [(w, c) for w, c in zip(worlds['test'], candidate_lists) if c]
        utility, count, edge_count = {}, {}, []
        for w, candidates in used:
            edge_count.append(len(candidates))
            truth = {frozenset((a, b)): p for a, b, p in candidates}
            lookup = {m['member_id']: m for m in w['state']['members']}
            batch = scale(merge([build_graph(w, candidates)]))
            soft = lambda a, b: sum(lookup[a]['fields'][k] is not None and lookup[a]['fields'][k] == lookup[b]['fields'][k] for k in SOFT)
            weights = {'shared_answers': [[soft(a, b) for a, b, _ in candidates]],
                       'classical_formula': [[classical(w, lookup, a, b) for a, b, _ in candidates]],
                       'simulator_truth_upper_bound': [[p for _, _, p in candidates]]}
            for name in ('logistic_regression', 'mlp', 'graphsage', 'gat'):
                weights[name] = [f(batch).tolist() for f in scorers[name]]
            rng = random.Random(w['seed'])
            weights['random'] = [[rng.random() for _ in candidates] for _ in range(5)]
            for name, versions in weights.items():
                for label, solver in (('greedy', greedy), ('blossom', blossom), ('blossom_weight_only', blossom_weight_only)):
                    results = [solver([(float(v), a, b) for v, (a, b, _) in zip(version, candidates)]) for version in versions]
                    utility.setdefault(f'{label}:{name}', []).append(np.mean([sum(truth[frozenset(p)] for p in r) for r in results]))
                    count.setdefault(f'{label}:{name}', []).append(np.mean([len(r) for r in results]))
        base = np.array(utility['blossom:classical_formula'])
        matching[scenario] = {k: {'expected_mutual_yes': mean_ci(v), 'pairs': float(np.mean(count[k])),
                                  'minus_blossom_classical': mean_ci(np.array(v) - base),
                                  'minus_blossom_logistic': mean_ci(np.array(v) - utility['blossom:logistic_regression'])}
                              for k, v in utility.items()}
        sizes[scenario] = {'pools': len(used), 'mean_candidate_pairs': float(np.mean(edge_count))}
    print('matched', round(time.time() - started), 's', flush=True)

    # ---- graph diagnostics -----------------------------------------------------------------------
    spectra = [spectrum(g.edge_index, g.num_nodes) for g in graphs['test']]
    spectral = {k: float(np.mean([s[k] for s in spectra])) for k in spectra[0]}
    depth = {}
    for layers in (1, 2, 4, 8):
        rows = []
        for s in range(3):
            model = fit('sage', train, val, s, **chosen['graphsage'], layers=layers)[0]
            with torch.no_grad():
                z = model.encoder(test.x, test.edge_index)
            rows.append({**smoothing(z, test.edge_index), 'test_roc_auc': float(roc_auc_score(y, predict_logits(model, test)))})
        depth[str(layers)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    depth['input_features'] = smoothing(test.x, test.edge_index)

    with torch.no_grad():
        z = models['graphsage'][0].encoder(test.x, test.edge_index).numpy()
    raw = merge(graphs['test']).x.numpy()
    answered = np.expm1(raw[:, -5]) + np.expm1(raw[:, -4])
    shown = answered > 0
    pca = PCA(2).fit(z[shown])
    projection = {'xy': np.round(pca.transform(z[shown]), 4).tolist(), 'explained_variance': pca.explained_variance_ratio_.tolist(),
                  'yes_share': np.round(np.expm1(raw[:, -5])[shown] / answered[shown], 4).tolist()}

    result = {
        'status': 'simulated_not_observed_product_performance',
        'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'torch_geometric': torch_geometric.__version__,
                        'sklearn': sklearn.__version__, 'networkx': nx.__version__},
        'design': {'cutoff_day': CUTOFF, 'target': 'recorded mutual yes', 'training_seeds': len(SEEDS), 'bootstrap_resamples': RESAMPLES,
                   'pool_seeds': {k: [v[0], v[-1]] for k, v in SPLIT_SEEDS.items()}},
        'data': {s: {'pools': len(graphs[s]), 'targets': int(sum(len(g.y) for g in graphs[s])), 'mutual_yes': int(sum(g.y.sum() for g in graphs[s]))}
                 for s in graphs} | {'public_pools': {'pools': 10, 'targets': int(len(public_y)), 'mutual_yes': int(public_y.sum())}},
        'chosen_settings': chosen, 'link_prediction_test': link, 'graphsage_minus_graphsage_no_messages': messages,
        'link_prediction_public_pools': public_link, 'random_negative_study': random_negative_study,
        'matching_scenarios': sizes, 'matching': matching, 'message_graph_spectrum_mean': spectral,
        'depth_study': depth, 'runtime_seconds': round(time.time() - started, 1)}
    (HERE / 'metrics_verified.json').write_text(json.dumps(result, indent=2) + '\n')
    (HERE / 'figure_data.json').write_text(json.dumps({'curves': curves, 'projection': projection}) + '\n')
    return result


if __name__ == '__main__':
    main()
