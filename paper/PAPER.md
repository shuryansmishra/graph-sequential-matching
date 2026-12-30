# When a graph neural network does not help: link prediction and blossom matching for reciprocal introductions

**Shuryans Mishra** · 30 December 2026 · [PDF version](PAPER.pdf)

**Abstract.** Reciprocal matching systems must decide which pairs of people to introduce, and an introduction succeeds only if both say yes. We ask whether graph neural networks predict these outcomes better than simple methods, and whether better scores give better matchings. Using a synthetic simulator, we train GraphSAGE and GAT on 120 pools and test on 60 pools never seen in training, with real failed introductions as negatives. Neither network reliably beats logistic regression (ROC-AUC 0.580 and 0.602 against 0.604), and the simulator's own hidden probabilities reach only 0.713. Learned weights do not measurably improve maximum-weight matching over a hand-written formula. The solver does matter: with that formula, Edmonds' blossom algorithm yields 0.113 more expected mutual yeses per pool than greedy selection (95% interval 0.050 to 0.181) in a crowded one-day market. We also show that the common practice of sampling random negatives would have reported a ROC-AUC of 0.977 for a model that scores 0.539 on real outcomes.

## 1. Introduction

In reciprocal recommendation, a match needs interest from both sides. Work on online dating has found that users' past behaviour can predict replies better than profile content alone ([Xia et al., 2015](https://arxiv.org/abs/1501.06247)). Past introductions form a graph, so a graph neural network is a natural candidate for the task.

This study extends an earlier project on sequential matching, which scores pairs with a hand-written compatibility formula and selects them with Edmonds' blossom algorithm ([Edmonds, 1965](https://doi.org/10.4153/CJM-1965-045-4), not read in full). We ask three questions:

1. Do GraphSAGE and GAT predict mutual acceptance better than logistic regression on the same pair features?
2. Do learned weights improve the matching?
3. How much does the choice of negative examples change the conclusion?

The contribution is a careful negative result on synthetic data, together with an evaluation design that avoids three known evaluation pitfalls.

## 2. Related work

**Models.** GraphSAGE learns how to aggregate neighbour features, so it applies to nodes and whole graphs unseen in training ([Hamilton et al., 2017](https://arxiv.org/abs/1706.02216)). Graph attention networks weight neighbours by learned attention ([Veličković et al., 2017](https://arxiv.org/abs/1710.10903), not read in full). Their original attention ranks neighbours in the same order for every node, which GATv2 corrects ([Brody et al., 2021](https://arxiv.org/abs/2105.14491)).

**Evaluation.** Scores are inflated when the links to be predicted also carry messages ([Zhu et al., 2023](https://arxiv.org/abs/2306.00899)) and when negatives are easy random pairs ([Li et al., 2023](https://arxiv.org/abs/2306.10453)). Model rankings can also change with the data split ([Shchur et al., 2018](https://arxiv.org/abs/1811.05868)).

**Decisions.** A model trained for prediction accuracy may not give the best downstream decision ([Wilder et al., 2019](https://arxiv.org/abs/1905.13732)), so we report matching value as well as prediction scores.

## 3. Data

All people and outcomes are synthetic. In the simulator, person $i$ accepts person $j$ with probability

$$P(i \to j) = \sigma(-0.25 + b_i + f_{ij} + \xi_{ij}),$$

where $b_i \sim \mathcal{N}(0, 0.7^2)$ is a hidden personal tendency, $f_{ij}$ is the fit between four of their preference answers, and $\xi_{ij} \sim \mathcal{N}(0, 0.45^2)$ is chemistry shared by the pair. Each person also has a hidden reply rate between 0.55 and 0.98. The label is a *recorded mutual yes*: both people replied, and both said yes.

The ten pools shipped with the original project contain 613 introductions and 84 mutual yeses, too few to train and test a network. We therefore generated new 200-person pools from declared random seeds. The kit's baseline policy ran each pool for 60 days. We took a snapshot of what was visible on day 30, and used the introductions from day 30 onwards as prediction targets.

| Split | Pools | Introductions | Mutual yeses |
|---|---|---|---|
| Training | 120 | 2,750 | 408 |
| Validation | 30 | 730 | 113 |
| Test | 60 | 1,423 | 205 |

## 4. Method

**Graph.** Nodes are people. Edges are introductions made before day 30. Node features are age, gender, zone, preference answers with indicators for missing and declined ones, and counts of past answers. Target pairs never appear as edges.

**Pair features.** Every learned model receives the same 20 features: agreement and disagreement on seven preferences, the age gap, and summaries of both people's past answers and replies.

**Models.** GraphSAGE and GAT (with GATv2 layers) use two layers of width 32. For embeddings $z_i, z_j$ and pair features $p_{ij}$, the score is

$$s_{ij} = \mathrm{MLP}\left([\,z_i + z_j,\; z_i \odot z_j,\; |z_i - z_j|,\; p_{ij}\,]\right),$$

which does not change when the two people swap places. The comparisons are logistic regression, a small neural network without a graph, GraphSAGE with its messages switched off, and the project's original formula, which needs no training.

**Training.** We used binary cross-entropy, AdamW and early stopping on validation loss. Each network had the same four-setting search and five training seeds.

**Uncertainty.** Intervals are 95% percentile intervals from 1,000 resamples of whole pools. Differences are paired on the same resamples.

**Matching.** Given weights $w_{ij}$, we solve

$$\max_{x}\ \sum_{(i,j)} w_{ij}\,x_{ij} \quad \text{subject to} \quad \sum_j x_{ij} \le 1,\ x_{ij} \in \{0, 1\}.$$

As in the original project, the blossom solver first maximises the number of pairs. Greedy selection repeatedly takes the highest-weight pair still available. We score a matching by its expected number of mutual yeses under the simulator's hidden probabilities, which no model sees.

Few people are free on day 30: only 38 of the 60 test pools had any allowed pair, and those had 2.8 on average. We therefore also use a *crowded market*, which treats everyone who has arrived as free and all disclosed constraints as known. It has 47 allowed pairs per pool.

## 5. Results

![Training curves, embeddings and matching value.](../gnn_extension/figures/GNN_Matching_Diagnostic_Dashboard.png)

*Figure 1. (a) Training and validation curves for one training seed. (b) First two principal components of GraphSAGE embeddings, for people with at least one past answer. (c) Matching value in the crowded market, relative to blossom with the original formula.*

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

**Prediction.** No learned model is reliably better than logistic regression. Switching GraphSAGE's messages on changes ROC-AUC by -0.013 (-0.033 to +0.007), so the graph adds nothing measurable.

**Matching.** Learned weights give almost the same matching value as the original formula. Greedy selection is worse than blossom with the original formula, and blossom's average is higher for every weight source tested. With the hidden true probabilities as weights, the two solvers are nearly equal.

**Negative sampling.** We also trained GraphSAGE on true matches against randomly sampled pairs. It reaches ROC-AUC 0.977 on a test built the same way. On real introductions, the same models score 0.539 (0.499 to 0.577). Very few random pairs could be introduced at all, so this model largely learns who may be introduced, not who will say yes.

**Graph structure.** For the normalised Laplacian $L = I - D^{-1/2} A D^{-1/2}$, the number of zero eigenvalues equals the number of connected components. The average test graph has 67 edges, 139 components and 127 people with no past introduction. The second-smallest eigenvalue (the Fiedler value) is therefore 0. Within the largest component, which has 29 people on average, it is 0.030.

**Over-smoothing.** We measured the squared distance between neighbours' embeddings relative to that between random connected people, a scaled form of Dirichlet energy ([Rusch et al., 2023](https://arxiv.org/abs/2303.10993)). It fell from 0.78 with one layer to 0.06 with eight. Test ROC-AUC did not fall (0.579 to 0.600), probably because the decoder also receives the pair features directly.

**Original pools.** On the ten shipped pools, cut at day 15, only 157 introductions and 26 mutual yeses are usable. The original formula scores highest at 0.670 (0.589 to 0.749), and the intervals for the learned models are wide. We treat this as a weak check.

## 6. Discussion

Two features of the problem may explain the result. First, outcomes depend on the two people and on chance. A partner's other partners have no direct effect, so messages carry little that the pair features lack. Second, much of each outcome is unpredictable: even the true probabilities reach only 0.713.

The practical lesson is about evaluation. With random negatives alone, the model would have looked almost perfect. A graph-free baseline and real failures showed otherwise.

## 7. Limitations

- All data comes from one simulator and one of its six scenarios. The results say nothing about real people, and graph methods may help where behaviour spreads between neighbours.
- The baseline policy chose which pairs were introduced, so the models learn only from pairs it selected.
- The matching test covers one day, and the crowded market is hypothetical. In the original project's separate 60-day test, the full policy scores below the greedy baseline (0.250 against 0.389 mutual second-meeting intentions per 100 members, 18 episodes). Our one-day result does not change that.
- The hyperparameter search was small.
- The crowded market replaced a first scenario after the initial test run, because that scenario was identical to the day-30 one. No model or prediction score changed.
- Except where marked, the cited papers were read through automatic summaries of their full text.

## 8. Conclusion

On this simulator, graph neural networks do not improve on logistic regression, and learned weights do not improve the matching. Using a global matching solver does help in a crowded one-day market. Reporting real failed introductions, a graph-free baseline and an upper bound made that visible.

## Reproducibility

Code, seeds, tests and every reported number are in this repository. See [gnn_extension/README.md](../gnn_extension/README.md) for the commands and [metrics_verified.json](../gnn_extension/metrics_verified.json) for the numbers.

**Acknowledgement.** The code, experiments and text were produced with the help of Claude, an AI system by Anthropic, under the author's direction. The simulator and the original data come from the [Vouchsafe Sequential Matching Problem](https://github.com/RomeoJulietLove/The-Sequential-Matching-Problem) kit.

## References

- Brody, S., Alon, U., Yahav, E. (2021). [How Attentive are Graph Attention Networks?](https://arxiv.org/abs/2105.14491) arXiv:2105.14491.
- Edmonds, J. (1965). [Paths, Trees, and Flowers](https://doi.org/10.4153/CJM-1965-045-4). *Canadian Journal of Mathematics*. (not read in full)
- Hamilton, W. L., Ying, R., Leskovec, J. (2017). [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216). arXiv:1706.02216.
- Li, J., Shomer, H., et al. (2023). [Evaluating Graph Neural Networks for Link Prediction: Current Pitfalls and New Benchmarking](https://arxiv.org/abs/2306.10453). arXiv:2306.10453.
- Rusch, T. K., Bronstein, M. M., Mishra, S. (2023). [A Survey on Oversmoothing in Graph Neural Networks](https://arxiv.org/abs/2303.10993). arXiv:2303.10993.
- Shchur, O., Mumme, M., et al. (2018). [Pitfalls of Graph Neural Network Evaluation](https://arxiv.org/abs/1811.05868). arXiv:1811.05868.
- Veličković, P., Cucurull, G., et al. (2017). [Graph Attention Networks](https://arxiv.org/abs/1710.10903). arXiv:1710.10903. (not read in full)
- Wilder, B., Ewing, E., et al. (2019). [End to end learning and optimization on graphs](https://arxiv.org/abs/1905.13732). arXiv:1905.13732.
- Xia, P., et al. (2015). [Reciprocal Recommendation System for Online Dating](https://arxiv.org/abs/1501.06247). arXiv:1501.06247.
- Zhu, J., Zhou, Y., et al. (2023). [Pitfalls in Link Prediction with Graph Neural Networks: Understanding the Impact of Target-link Inclusion & Better Practices](https://arxiv.org/abs/2306.00899). arXiv:2306.00899.
