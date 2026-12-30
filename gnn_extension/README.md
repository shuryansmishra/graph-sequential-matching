# Graph neural network extension

**Question:** can a graph neural network predict which introductions end in a mutual yes better than simple methods, and does that lead to better matchings?

**Answer on this simulator: no.** GraphSAGE and GAT were no better than logistic regression, and none of the learned weights improved the blossom matching over the original formula. The solver did matter: with the original formula, blossom beat greedy by 0.113 expected mutual yeses per pool (95% interval 0.050 to 0.181), and its average was higher for every other weight source too. All data is synthetic, so none of this describes real people.

![Dashboard](figures/GNN_Matching_Diagnostic_Dashboard.png)

*(a) Training and validation curves for one training seed. (b) First two principal components of GraphSAGE embeddings, for people with at least one past answer. (c) Matching value in the crowded what-if market, 60 pools.*

## Results

<!-- gnn-results:start -->
| Model | Test ROC-AUC | Test average precision | ROC-AUC minus logistic regression |
|---|---|---|---|
| Original formula (no training) | 0.574 (0.539 to 0.611) | 0.187 (0.157 to 0.226) | -0.029 (-0.063 to +0.004) |
| Logistic regression | 0.604 (0.567 to 0.644) | 0.205 (0.168 to 0.255) | reference |
| Small neural network, no graph | 0.591 (0.555 to 0.633) | 0.184 (0.156 to 0.227) | -0.013 (-0.032 to +0.006) |
| GraphSAGE, 2 layers | 0.580 (0.548 to 0.617) | 0.201 (0.170 to 0.245) | -0.024 (-0.052 to +0.006) |
| GraphSAGE with messages switched off | 0.592 (0.555 to 0.631) | 0.197 (0.167 to 0.241) | -0.011 (-0.033 to +0.011) |
| GAT (GATv2), 2 layers | 0.602 (0.571 to 0.637) | 0.206 (0.173 to 0.250) | -0.002 (-0.027 to +0.025) |
| Simulator's hidden truth (upper bound) | 0.713 (0.673 to 0.752) | 0.290 (0.241 to 0.350) | +0.109 (+0.071 to +0.147) |

60 unseen pools, 1,423 introductions, 205 mutual yeses (base rate 0.144). Brackets are 95% intervals from resampling whole pools. Learned networks are averaged over 5 training seeds.

| Pair weights | Greedy matching | Edmonds' blossom | Blossom minus blossom with original formula |
|---|---|---|---|
| Random | 1.956 (1.808 to 2.099) | 2.163 (1.996 to 2.331) | -0.090 (-0.140 to -0.038) |
| Original formula (no training) | 2.140 (1.976 to 2.300) | 2.253 (2.077 to 2.419) | +0.000 (+0.000 to +0.000) |
| Logistic regression | 2.086 (1.930 to 2.237) | 2.260 (2.092 to 2.426) | +0.007 (-0.035 to +0.048) |
| GraphSAGE, 2 layers | 2.094 (1.934 to 2.249) | 2.243 (2.075 to 2.399) | -0.010 (-0.050 to +0.033) |
| GAT (GATv2), 2 layers | 2.091 (1.932 to 2.242) | 2.259 (2.082 to 2.430) | +0.006 (-0.035 to +0.050) |
| Simulator's hidden truth (upper bound) | 2.630 (2.431 to 2.836) | 2.643 (2.448 to 2.828) | +0.390 (+0.333 to +0.448) |

Expected mutual yeses per pool in the crowded what-if market, scored with the simulator's hidden probabilities.
<!-- gnn-results:end -->

Every number is in [metrics_verified.json](metrics_verified.json), and `write_tables.py` fills the tables from it.

**Random negatives would have misled us.** GraphSAGE trained with randomly sampled non-pairs scores ROC-AUC 0.977 at telling real matches from random pairs. The same models score 0.539 (0.499 to 0.577) at the real question, which introductions succeed. Very few random pairs could be introduced at all, so the first task is easy and useless for matching.

**Why the graph adds so little**
- The message graph is sparse: on average 67 past introductions among 200 people, 127 of them with none, in 139 separate components. The Fiedler value of the whole graph is therefore 0. Inside the largest component (29 people on average) it is 0.030.
- In the simulator, a person's answer depends on their own habits, how well the two fit, and chance. Partners' other partners have no direct effect, so there is little for message passing to find.
- Even the simulator's true probabilities reach only 0.713 ROC-AUC, because much of each outcome is chance.

**Over-smoothing.** From 1 to 8 GraphSAGE layers, the distance between neighbours' embeddings fell from 0.78 to 0.06 of the distance between random connected people, so the embeddings did over-smooth. Test ROC-AUC did not fall (0.579 to 0.600), probably because the decoder also sees the pair features directly. These runs use 3 training seeds.

**Shipped pools.** On the ten original pools, cut at day 15, there are only 157 usable introductions and 26 mutual yeses. The intervals are wide and the original formula had the highest score (0.670, 0.589 to 0.749). Treat this as a weak check.

## Method and reasons

| Choice | Reason |
|---|---|
| New pools from declared seeds: 120 training, 30 validation, 60 test | The shipped data has 84 mutual yeses, too few to test a network |
| Whole pools held out, not `RandomLinkSplit` | Random link splits ignore time and can mix one pool across training and test. GraphSAGE was designed for unseen nodes and graphs ([Hamilton 2017](https://arxiv.org/abs/1706.02216)) |
| Graph from introductions before day 30, targets from day 30 on | Target links must not carry messages, or the test leaks ([Zhu 2023](https://arxiv.org/abs/2306.00899)) |
| Real failed introductions as negatives | Easy random negatives inflate link-prediction scores ([Li 2023](https://arxiv.org/abs/2306.10453)), and a pair never introduced is not a "no" |
| Logistic regression and a graph-free network on the same pair features | Simple baselines are often under-reported ([Li 2023](https://arxiv.org/abs/2306.10453)) |
| GraphSAGE with messages switched off | Isolates what the graph itself contributes |
| GATv2 layer for GAT | The original layer ranks neighbours the same way for every node ([Brody 2021](https://arxiv.org/abs/2105.14491)) |
| Five training seeds, intervals over pools | Rankings from a single split are fragile ([Shchur 2018](https://arxiv.org/abs/1811.05868)) |
| Matching value reported as well as ROC-AUC | Better predictions do not always give better decisions ([Wilder 2019](https://arxiv.org/abs/1905.13732)) |
| Dirichlet energy as the main over-smoothing measure | Mean average distance, also in the JSON, fails the survey's definition of a similarity measure ([Rusch 2023](https://arxiv.org/abs/2303.10993)) |
| Symmetric decoder | A mutual yes belongs to the pair, so swapping the two people must not change the score |

The target is a *recorded* mutual yes. An introduction where someone never answered counts as not successful, but not as a "no" in that person's history.

Models were chosen on validation pools only. One change came after the first test run: the first what-if matching scenario turned out identical to the day-30 one, with under 3 candidate pairs per pool, so it was replaced by the crowded market. No model or link-prediction score changed.

## Limits

- The matching test is a single day, not a full 60-day episode. The learned weights are not connected to `policy.py`.
- The crowded market is hypothetical: it treats everyone who has arrived as free. On the actual day-30 snapshot, 38 of 60 pools had any candidate pair, with 2.8 pairs on average, and the learned methods could not be separated from the original formula.
- The hyperparameter search was small (4 settings per network), and only the `development` scenario was used.
- The papers above were read through automatic summaries of their full text.

## Run it

```bash
pip install -r gnn_extension/requirements.txt
python -m gnn_extension.worlds          # generate pools, about 4 minutes on 4 cores
python -m gnn_extension.eval_and_match  # train and test, about 4 minutes on CPU
python -m gnn_extension.make_figure
python -m gnn_extension.write_tables
python -m unittest                      # original tests and the new ones
```

| File | Role |
|---|---|
| `worlds.py` | Synthetic pools, day-30 snapshots, hidden truth for scoring only |
| `build_pyg_graph.py` | Snapshot to PyTorch Geometric graph and pair features |
| `models.py`, `train.py` | GraphSAGE, GAT and graph-free network; training and tuning |
| `spectral_diagnostics.py` | Normalised Laplacian and over-smoothing measures |
| `eval_and_match.py` | Full experiment, writes `metrics_verified.json` |
| `test_gnn_extension.py` | Leakage, symmetry, repeatability and metric tests |
