"""Edge girth and conditional topology moments on each individual simple graph."""
from dataclasses import dataclass

import numpy as np

from .config import BASE_KEY
from .legacy import ft


GROUPS, WIDTH = BASE_KEY[0], 4 * BASE_KEY[1]
EDGE_DIM = GROUPS * WIDTH * (WIDTH + 1) // 2


def _bridges(neighbors):
    """Iterative low-link DFS, with one iterator per active vertex."""
    n = len(neighbors)
    discovery = [-1] * n
    low = [-1] * n
    parent = [-1] * n
    bridges = set()
    clock = 0
    for root in range(n):
        if discovery[root] >= 0:
            continue
        discovery[root] = low[root] = clock
        clock += 1
        stack = [(root, iter(neighbors[root]))]
        while stack:
            u, children = stack[-1]
            v = next(children, None)
            if v is None:
                stack.pop()
                p = parent[u]
                if p >= 0:
                    if low[u] > discovery[p]:
                        bridges.add((min(p, u), max(p, u)))
                    low[p] = min(low[p], low[u])
            elif discovery[v] < 0:
                parent[v] = u
                discovery[v] = low[v] = clock
                clock += 1
                stack.append((v, iter(neighbors[v])))
            elif v != parent[u]:
                low[u] = min(low[u], discovery[v])
    return bridges


def _cycle_role(neighbors, start, end, seen, mark):
    """Return a zero-based bin for the shortest alternative path on a non-bridge."""
    frontier = [start]
    seen[start] = mark
    for depth in range(1, 6):
        following = []
        for u in frontier:
            for v in neighbors[u]:
                # Ignore the direct edge. We stop at end, so never traverse its reverse.
                if v == end:
                    if u != start:
                        return depth - 2
                elif seen[v] != mark:
                    seen[v] = mark
                    following.append(v)
        frontier = following
    return 4


def edge_roles(adj):
    """Return (2,m) endpoints and m role indices for canonical bidirected CSR input."""
    n = adj.shape[0]
    neighbors = [adj.indices[adj.indptr[i]:adj.indptr[i+1]].tolist() for i in range(n)]
    bridges = _bridges(neighbors)
    left, right = adj.nonzero()
    keep = left < right
    ends = np.stack((left[keep], right[keep]))
    bins = np.empty(ends.shape[1], np.int64)
    seen = [-1] * n
    for idx, (u, v) in enumerate(zip(*ends)):
        if (u, v) in bridges:
            bins[idx] = 5
        else:
            bins[idx] = _cycle_role(neighbors, int(u), int(v), seen, idx)
    return ends, bins


def conditional_moments(z, ends):
    """Role endpoint mean and symmetric cross-covariance, without the base n+/2."""
    left, right = ends
    m = len(left)
    if m == 0:
        raise ValueError('empty role must be masked')
    degree = np.bincount(left, minlength=z.shape[1]) + np.bincount(right, minlength=z.shape[1])
    mu = (z.swapaxes(1, 2) @ degree) / (2 * m)
    covariance = np.zeros((len(z), z.shape[2], z.shape[2]))
    for start in range(0, m, 2048):
        block = slice(start, start+2048)
        a = z[:, left[block]] - mu[:, None, :]
        b = z[:, right[block]] - mu[:, None, :]
        covariance += a.swapaxes(1, 2) @ b
    return mu, ft.sym(covariance / m)


def pair_weights(counts, tau):
    """Build J in lexicographic pair order. Absent pairs stay zero even for tau=0."""
    if tau < 0 or not np.isfinite(tau):
        raise ValueError('invalid shrinkage')
    n, roles = counts.shape
    first, second = np.triu_indices(roles, k=1)
    supported = (counts[:, first] > 0) & (counts[:, second] > 0)
    penalty = tau / np.maximum(counts, 1)
    h = supported / (1. + penalty[:, first] + penalty[:, second])
    J = np.zeros((n, len(first), roles))
    pairs = np.arange(len(first))
    J[:, pairs, first] = h
    J[:, pairs, second] = -h
    return J


def _outer_vectors(means):
    outer = means[..., :, None] * means[..., None, :]
    return ft.svec(outer).reshape(*means.shape[:-2], EDGE_DIM) / np.sqrt(GROUPS)


@dataclass
class RoleFeatures:
    """One domain's six sufficient statistics, discarded after its task."""
    active: np.ndarray
    counts: np.ndarray
    means: np.ndarray
    moments: np.ndarray
    extra: np.ndarray | None

    @classmethod
    def allocate(cls, n, extra):
        return cls(np.zeros(n, np.int64), np.zeros((n, 6), np.int64),
                   np.zeros((n, 6, GROUPS, WIDTH)), np.zeros((n, 6, EDGE_DIM)),
                   np.empty((n, 2*EDGE_DIM)) if extra else None)

    def record(self, index, adj, z):
        ends, roles = edge_roles(adj)
        self.active[index] = np.count_nonzero(np.diff(adj.indptr))
        self.counts[index] = np.bincount(roles, minlength=6)
        for role in np.flatnonzero(self.counts[index]):
            mean, moment = conditional_moments(z, ends[:, roles == role])
            self.means[index, role] = mean
            self.moments[index, role] = ft.svec(moment).ravel() / np.sqrt(GROUPS)

    def _coarse(self):
        """Pool (3,4), (5,6), long cycles and bridges, retaining between-role variation."""
        n = len(self.active)
        counts = np.column_stack((self.counts[:, :2].sum(1), self.counts[:, 2:4].sum(1),
                                  self.counts[:, 4:]))
        pooled = np.empty((n, 4, EDGE_DIM))
        pooled[:, 2:] = self.moments[:, 4:]
        for dst, first in enumerate((0, 2)):
            second = first + 1
            total = np.maximum(counts[:, dst], 1)
            for start in range(0, n, 128):
                sl = slice(start, start+128)
                a = (self.counts[sl, first] / total[sl])[:, None]
                b = (self.counts[sl, second] / total[sl])[:, None]
                difference = self.means[sl, first] - self.means[sl, second]
                pooled[sl, dst] = (a * self.moments[sl, first] + b * self.moments[sl, second]
                                   + a * b * _outer_vectors(difference))
        return counts, pooled

    def _global_center(self, shares):
        # Changing the centering point adds (mu_r - mu)(mu_r - mu)^T.
        pooled = np.empty_like(self.moments)
        for start in range(0, len(self.active), 32):
            sl = slice(start, start+32)
            mean = np.einsum('nr,nrld->nld', shares[sl], self.means[sl])
            diff = self.means[sl] - mean[:, None]
            diff[self.counts[sl] == 0] = 0.
            pooled[sl] = self.moments[sl] + _outer_vectors(diff)
        return pooled

    def variant(self, feature='gradient', bins='fine6', tau=4.):
        """Return J and C with raw H = J @ C, leaving beta and Q to the source solver."""
        n = len(self.active)
        if bins == 'coarse4' and feature == 'gradient':
            counts, moments = self._coarse()
            return pair_weights(counts, tau), moments
        if bins != 'fine6':
            raise ValueError('unregistered role partition')
        if feature in ('gradient', 'random_Q', 'variance_Q', 'full_I15'):
            return pair_weights(self.counts, tau), self.moments
        shares = self.counts / np.maximum(1, self.counts.sum(axis=1, keepdims=True))
        if feature == 'global_center':
            return pair_weights(self.counts, tau), self._global_center(shares)
        if feature == 'weighted_moments':
            return np.eye(6)[None, :, :] * shares[:, :, None], self.moments
        if feature in ('counts_shares', 'counts_shares_means'):
            blocks = [self.counts, shares]
            if feature == 'counts_shares_means':
                blocks.append(self.means.reshape(n, -1))
            direct = np.hstack(blocks)
        elif feature == 'extra_global_18_groups' and self.extra is not None:
            direct = self.extra
        else:
            raise ValueError('unknown or unavailable role design')
        return np.ones((n, 1, 1)), direct[:, None, :]
