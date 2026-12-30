"""Smoke and leakage tests. Skipped when the extension's own requirements are not installed."""
import copy
import importlib.util
import unittest

READY = all(importlib.util.find_spec(m) for m in ('torch', 'torch_geometric', 'sklearn', 'scipy'))
if READY:
    import numpy as np
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from .build_pyg_graph import build_graph
    from .eval_and_match import weighted_metrics
    from .models import LinkPredictor
    from .spectral_diagnostics import adjacency, normalized_laplacian, spectrum
    from .train import fit, merge, sampled_pairs
    from .worlds import SPLIT_SEEDS, public_world


@unittest.skipUnless(READY, 'pip install -r gnn_extension/requirements.txt')
class GnnExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worlds = [public_world(f'public_{i:02d}') for i in range(1, 5)]
        cls.graphs = [build_graph(w) for w in cls.worlds]

    def test_split_seeds_are_disjoint(self):
        train, val, test = (set(SPLIT_SEEDS[k]) for k in ('train', 'val', 'test'))
        self.assertFalse(train & val or train & test or val & test)
        self.assertFalse((train | val | test) & set(range(20261000, 20261010)))  # shipped pools

    def test_targets_carry_no_messages(self):
        for g in self.graphs:
            messages = {frozenset(e) for e in g.edge_index.t().tolist()}
            self.assertFalse(messages & {frozenset(p) for p in g.pair_index.t().tolist()})

    def test_labels_do_not_reach_inputs(self):
        flipped = copy.deepcopy(self.worlds[0])
        for t in flipped['targets']:
            t[2] = 1 - t[2]
        a, b = self.graphs[0], build_graph(flipped)
        for key in ('x', 'edge_index', 'pair_attr'):
            self.assertTrue(torch.equal(a[key], b[key]))
        self.assertFalse(torch.equal(a.y, b.y))

    def test_snapshot_holds_nothing_from_the_future(self):
        for w in self.worlds:
            day = w['state']['day']
            self.assertTrue(all(e['observed_day'] <= day for e in w['state']['feedback']))
            self.assertTrue(all(i['assigned_day'] < day for i in w['state']['introductions']))
            self.assertNotIn('truth', w['state']['members'][0])

    def test_prediction_ignores_pair_order(self):
        g = self.graphs[0]
        swapped = g.clone()
        swapped.pair_index = g.pair_index.flip(0)
        for kind in ('sage', 'gat'):
            model = LinkPredictor(kind, g.x.size(1), g.pair_attr.size(1)).eval()
            self.assertTrue(torch.allclose(model(g), model(swapped), atol=1e-6))

    def test_every_model_trains_and_repeats(self):
        train, val = merge(self.graphs[:3]), merge(self.graphs[3:])
        for kind in ('mlp', 'sage', 'gat'):
            first, second = (fit(kind, train, val, 0, lr=.01, weight_decay=.01, epochs=5) for _ in range(2))
            self.assertTrue(np.isfinite(first[1]))
            self.assertEqual(first[1], second[1])

    def test_sampled_negatives_were_never_introduced(self):
        g = self.graphs[0]
        known = {frozenset(e) for e in torch.cat([g.edge_index, g.pair_index], 1).t().tolist()}
        drawn = sampled_pairs(g, 50, 0).t().tolist()
        self.assertTrue(drawn)
        self.assertFalse(known & {frozenset(e) for e in drawn})

    def test_laplacian_of_a_path(self):
        edges = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
        self.assertTrue(np.allclose(np.linalg.eigvalsh(normalized_laplacian(adjacency(edges, 3)).toarray()), [0, 1, 2]))
        s = spectrum(edges, 4)  # one extra isolated person
        self.assertEqual((s['components'], s['isolated_nodes'], s['zero_eigenvalues']), (2, 1, 2))
        self.assertAlmostEqual(s['fiedler_largest_component'], 1)

    def test_metrics_match_scikit_learn(self):
        rng = np.random.default_rng(0)
        y, score = rng.integers(0, 2, 80), rng.integers(0, 12, 80) / 12  # many ties
        weights = rng.integers(0, 3, (3, 80)).astype(float)
        ours = weighted_metrics(y, score, weights)
        for n, w in enumerate(weights):
            self.assertAlmostEqual(ours['roc_auc'][n], roc_auc_score(y, score, sample_weight=w))
            self.assertAlmostEqual(ours['average_precision'][n], average_precision_score(y, score, sample_weight=w))


if __name__ == '__main__':
    unittest.main()
