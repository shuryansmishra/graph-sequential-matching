# Changes from the original project

This copy starts from commit `1f9d66b` of [the original repository](https://github.com/shuryansmishra/The-One-Introduction-Problem-Round-1-Research-Note), which was not edited.

## Added
- [gnn_extension/](../gnn_extension/README.md): data generation, graph models, evaluation, figure, saved results and 9 tests
- [paper/](../paper/PAPER.md): research paper
- `CITATION.cff`, and a new section at the top of the README

## Unchanged
`kit.py`, `policy.py`, `evaluate.py`, `src/`, `data/`, `results/` and the original 31 tests.

## Known issues in the original project, not fixed here
- In the saved 60-day results, the full policy scores below the greedy baseline: 0.250 against 0.389.
- `docs/TECHNICAL_REPORT.md` calls the ablation hypotheses "confirmed", but they rest on 9 successes over 18 episodes.
- The report states an average of 0.25 s or less per call. `results/final.json` works out to about 0.68 s.
