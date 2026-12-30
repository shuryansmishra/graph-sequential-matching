"""Normalised Laplacian spectrum of the message graph, and over-smoothing measures."""
import numpy as np
import scipy.linalg
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def adjacency(edge_index, n):
    row, col = np.asarray(edge_index)
    return sp.coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()


def normalized_laplacian(adj):
    """L_sym = I - D^-1/2 A D^-1/2, with a zero row for isolated nodes."""
    degree = np.asarray(adj.sum(1)).ravel()
    inverse = np.where(degree > 0, 1 / np.sqrt(np.maximum(degree, 1)), 0)
    d = sp.diags(inverse)
    return sp.diags((degree > 0).astype(float)) - d @ adj @ d


def spectrum(edge_index, n):
    adj = adjacency(edge_index, n)
    degree = np.asarray(adj.sum(1)).ravel()
    count, label = connected_components(adj, directed=False)
    eigenvalues = scipy.linalg.eigvalsh(normalized_laplacian(adj).toarray())
    largest = np.flatnonzero(label == np.bincount(label).argmax())
    inner = scipy.linalg.eigvalsh(normalized_laplacian(adj[largest][:, largest]).toarray())
    return {'nodes': int(n), 'edges': int(adj.nnz // 2), 'components': int(count),
            'isolated_nodes': int((degree == 0).sum()), 'mean_degree': float(degree.mean()),
            'max_degree': int(degree.max()), 'zero_eigenvalues': int((eigenvalues < 1e-9).sum()),
            'largest_eigenvalue': float(eigenvalues[-1]), 'fiedler_full_graph': float(max(eigenvalues[1], 0)),
            'largest_component_nodes': int(len(largest)),
            'fiedler_largest_component': float(inner[1]) if len(inner) > 1 else None}


def smoothing(z, edge_index):
    """Differences across edges, divided by the overall spread so that layers of different scale compare.

    dirichlet_ratio: mean squared distance across edges / mean squared distance between random connected-node pairs.
    1 means neighbours are as different as strangers; 0 means neighbours are identical.
    mad: mean cosine distance across edges (Chen et al. 2020).
    """
    z = np.asarray(z, dtype=float)
    row, col = np.asarray(edge_index)
    used = z[np.unique(row)]
    spread = 2 * ((used - used.mean(0)) ** 2).sum(1).mean()
    norm = np.maximum(np.linalg.norm(z, axis=1), 1e-12)
    cosine = (z[row] * z[col]).sum(1) / (norm[row] * norm[col])
    return {'dirichlet_ratio': float(((z[row] - z[col]) ** 2).sum(1).mean() / max(spread, 1e-12)),
            'mad': float((1 - cosine).mean())}
