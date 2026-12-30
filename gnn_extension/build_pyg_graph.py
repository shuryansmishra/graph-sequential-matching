"""Turn one observed snapshot into a PyTorch Geometric graph.

Nodes: people. Message-passing edges: introductions made BEFORE the cutoff.
Supervision pairs: introductions made after it. The two sets never overlap, so no
target edge carries messages (the leak described by Zhu et al., arXiv:2306.00899).
"""
import numpy as np
import torch
from torch_geometric.data import Data

from .worlds import ROOT  # noqa: F401  (puts the repository root on sys.path)
from kit import GENDERS, OPTIONS, SOFT

ZONES = ['zone_a', 'zone_b', 'zone_c', 'zone_d']
HISTORY = ['introductions', 'said_yes', 'said_no', 'no_reply', 'received_yes', 'received_no']


def history_counts(state, index):
    counts = np.zeros((len(index), len(HISTORY)))
    partners = {}
    for intro in state['introductions']:
        a, b = intro['user_a'], intro['user_b']
        if a in index and b in index:
            partners[intro['introduction_id']] = {a: b, b: a}
            counts[index[a], 0] += 1
            counts[index[b], 0] += 1
    for e in state['feedback']:
        if e['event'] != 'introduction_response' or e['introduction_id'] not in partners:
            continue
        me, other = index[e['member_id']], index[partners[e['introduction_id']][e['member_id']]]
        if e['value'] == 'yes':
            counts[me, 1] += 1
            counts[other, 4] += 1
        elif e['value'] == 'no':
            counts[me, 2] += 1
            counts[other, 5] += 1
        else:
            counts[me, 3] += 1
    return counts


def node_features(state, counts):
    rows = []
    for m in state['members']:
        row = [(m['age'] - 33) / 8] + [float(m['gender'] == g) for g in GENDERS] + [float(m['zone'] == z) for z in ZONES]
        for k in SOFT:
            row += [float(m['fields'][k] == v) for v in OPTIONS[k]]
            row += [float(m['field_status'][k] == 'declined'), float(m['fields'][k] is None)]
        rows.append(row)
    return np.hstack([np.array(rows, dtype=float), np.log1p(counts)])


def pair_features(state, counts, pairs):
    """Order-independent features of a pair. Every learned model receives exactly these."""
    members = state['members']
    yes = (counts[:, 1] + 1) / (counts[:, 1] + counts[:, 2] + 2)
    reply = (counts[:, 1] + counts[:, 2] + 1.5) / (counts[:, 1:4].sum(1) + 2)
    rows = []
    for i, j in pairs:
        fa, fb = members[i]['fields'], members[j]['fields']
        row = []
        for k in SOFT:
            known = fa[k] is not None and fb[k] is not None
            row += [float(known and fa[k] == fb[k]), float(known and fa[k] != fb[k])]
        row += [abs(members[i]['age'] - members[j]['age']) / 5,
                yes[i] + yes[j], yes[i] * yes[j], reply[i] + reply[j], reply[i] * reply[j],
                np.log1p(counts[i, 0]) + np.log1p(counts[j, 0])]
        rows.append(row)
    return np.array(rows, dtype=float).reshape(-1, 2 * len(SOFT) + 6)


def build_graph(world, pairs=None):
    """`pairs` replaces the supervision pairs, to score candidates for matching."""
    state = world['state']
    index = {m['member_id']: n for n, m in enumerate(state['members'])}
    counts = history_counts(state, index)
    edges = sorted({tuple(sorted((index[i['user_a']], index[i['user_b']]))) for i in state['introductions']
                    if i['user_a'] in index and i['user_b'] in index})
    edge_index = torch.tensor(edges + [(b, a) for a, b in edges], dtype=torch.long).reshape(-1, 2).t()
    rows = world['targets'] if pairs is None else pairs
    chosen = [(index[a], index[b]) for a, b, _ in rows]
    tensor = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    return Data(x=tensor(node_features(state, counts)), edge_index=edge_index,
                # The name ends in "index", so PyG offsets it when graphs are batched.
                pair_index=torch.tensor(chosen, dtype=torch.long).reshape(-1, 2).t(),
                pair_attr=tensor(pair_features(state, counts, chosen)), y=tensor([r[2] for r in rows]))
