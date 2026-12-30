"""Training: BCEWithLogitsLoss, AdamW, early stopping on validation loss. Test pools are never touched here."""
import copy
import itertools

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.utils import negative_sampling

from .models import LinkPredictor

GRID = [dict(lr=lr, weight_decay=wd) for lr, wd in itertools.product((3e-3, 1e-2), (1e-3, 1e-1))]


class Scaler:
    """Standardises features with training-pool statistics only."""

    def __init__(self, batch):
        self.stats = {k: (batch[k].mean(0), batch[k].std(0).clamp_min(1e-6)) for k in ('x', 'pair_attr')}

    def __call__(self, batch):
        batch = batch.clone()
        for k, (mean, std) in self.stats.items():
            batch[k] = (batch[k] - mean) / std
        return batch


def without_edges(batch):
    batch = batch.clone()
    batch.edge_index = batch.edge_index[:, :0]
    return batch


def fit(kind, train, val, seed, lr, weight_decay, layers=2, epochs=400, patience=50, resample=None):
    """`resample(epoch)` may return a fresh training batch each epoch (used for sampled negatives)."""
    torch.manual_seed(seed)
    model = LinkPredictor(kind, train.x.size(1), train.pair_attr.size(1), layers=layers)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, waited, history = np.inf, None, 0, []
    for epoch in range(epochs):
        batch = train if resample is None else resample(epoch)
        model.train()
        optimiser.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(batch), batch.y)
        loss.backward()
        optimiser.step()
        logits = predict_logits(model, val)
        val_loss = F.binary_cross_entropy_with_logits(logits, val.y).item()
        history.append((loss.item(), val_loss, logits.numpy()))
        if val_loss < best - 1e-5:
            best, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), best, history


@torch.no_grad()
def predict_logits(model, batch):
    model.eval()
    return model(batch)


def tune(kind, train, val, **kwargs):
    """Every model gets the same small grid, scored on validation loss with one seed."""
    return min(GRID, key=lambda params: fit(kind, train, val, 0, **params, **kwargs)[1])


def sampled_pairs(graph, count, seed):
    """`count` random pairs that were never introduced before the cutoff nor used as targets."""
    known = torch.cat([graph.edge_index, graph.pair_index], 1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    return negative_sampling(known, num_nodes=graph.num_nodes, num_neg_samples=count)


def merge(graphs):
    return Batch.from_data_list(graphs)
