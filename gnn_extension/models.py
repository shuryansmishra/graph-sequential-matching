"""Link predictors that share one symmetric decoder, so they differ only in the encoder."""
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv, SAGEConv


class Encoder(nn.Module):
    def __init__(self, kind, in_dim, hidden=32, layers=2, dropout=.3, heads=4):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        for n in range(layers):
            size = in_dim if n == 0 else hidden
            if kind == 'sage':
                self.convs.append(SAGEConv(size, hidden))
            elif kind == 'gat':
                # GATv2 fixes the static attention of the original GAT layer (Brody et al., arXiv:2105.14491).
                self.convs.append(GATv2Conv(size, hidden // heads, heads=heads, residual=True))
            else:
                raise ValueError(kind)

    def forward(self, x, edge_index, all_layers=False):
        outputs = []
        for n, conv in enumerate(self.convs):
            x = conv(F.dropout(x, self.dropout, self.training), edge_index)
            if n < len(self.convs) - 1:
                x = F.relu(x)
            outputs.append(x)
        return outputs if all_layers else x


class LinkPredictor(nn.Module):
    """kind: 'sage', 'gat', or 'mlp' (pair features only, no graph)."""

    def __init__(self, kind, node_dim, pair_dim, hidden=32, layers=2, dropout=.3):
        super().__init__()
        self.encoder = None if kind == 'mlp' else Encoder(kind, node_dim, hidden, layers, dropout)
        size = pair_dim + (0 if kind == 'mlp' else 3 * hidden)
        self.decoder = nn.Sequential(nn.Linear(size, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, data):
        parts = [data.pair_attr]
        if self.encoder is not None:
            z = self.encoder(data.x, data.edge_index)
            a, b = z[data.pair_index[0]], z[data.pair_index[1]]
            parts += [a + b, a * b, (a - b).abs()]  # unchanged when the two people swap places
        return self.decoder(torch.cat(parts, 1)).squeeze(1)
