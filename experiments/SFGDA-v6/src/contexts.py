"""Target-only endpoint clustering, graph compositions and antisymmetric offsets."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist


def endpoint_centers(points, weights, count):
    """Rows are in canonical (graph ID, node index) order, including for exact ties."""
    mean = np.average(points, axis=0, weights=weights)
    first = cdist(points, mean[None], 'sqeuclidean')[:, 0].argmin()
    centers = [points[first]]
    nearest = np.full(len(points), np.inf)
    while len(centers) < count:
        distance = cdist(points, centers[-1][None], 'sqeuclidean')[:, 0]
        np.minimum(nearest, distance, out=nearest)
        index = nearest.argmax()
        if nearest[index] <= 1e-12:
            break
        centers.append(points[index])
    centers = np.stack(centers)
    for _ in range(8):
        labels = cdist(points, centers, 'sqeuclidean').argmin(axis=1)
        for index in range(len(centers)):
            mask = labels == index
            if mask.any():
                centers[index] = np.average(points[mask], axis=0, weights=weights[mask])
    return centers


def memberships(points, centers):
    """Nearest two endpoint types, with lower center index winning equal distances."""
    distances = cdist(points, centers, 'sqeuclidean')
    nearest = np.argsort(distances, axis=1, kind='stable')[:, :2]
    mass = np.zeros(nearest.shape)
    mass[:, 0] = 1.
    if len(centers) > 1:
        first, second = np.take_along_axis(distances, nearest, axis=1).T
        total = first + second
        live = total > 1e-12
        mass[live, 0] = second[live] / total[live]
        mass[live, 1] = first[live] / total[live]
    return nearest, mass


@dataclass
class Composition:
    # The sparse operator maps each edge response to its graph and endpoint-pair bins.
    operator: sparse.csr_matrix
    p: np.ndarray

    def conditional(self, responses, edge_score):
        sums = (self.operator @ responses).reshape(self.p.shape)
        error = float(np.max(np.abs(sums.sum(axis=1) - edge_score)))
        if not np.isfinite(error) or error > 1e-9 * (1. + np.max(np.abs(edge_score))):
            raise FloatingPointError('edge contribution reconstruction failed')
        conditional = np.divide(sums, self.p, out=np.zeros_like(sums), where=self.p > 0.)
        if not np.isfinite(conditional).all():
            raise FloatingPointError('non-finite conditional edge contribution')
        return conditional, error


def composition(descriptors, endpoints, graph_index, n, count):
    """One shared target batch fit per count, independent of all model coefficients."""
    left, right = endpoints
    edges = len(graph_index)
    sizes = np.bincount(graph_index, minlength=n)
    bins = count * (count + 1) // 2 + 1
    if edges == 0:
        operator = sparse.csr_matrix((n * bins, 0))
    else:
        # Each graph distributes total weight 1 across its non-isolated endpoints.
        half = .5 / sizes[graph_index]
        weights = (np.bincount(left, half, minlength=len(descriptors))
                   + np.bincount(right, half, minlength=len(descriptors)))
        active = weights > 0.
        points = descriptors[active]
        centers = endpoint_centers(points, weights[active], count)
        types, mass = memberships(points, centers)
        compact = np.cumsum(active) - 1
        left, right = compact[left], compact[right]

        # Up to four assignments per edge. CSR sums duplicates for unordered pairs.
        rows, values = [], []
        for i in range(types.shape[1]):
            for j in range(types.shape[1]):
                a, b = types[left, i], types[right, j]
                lo, hi = np.minimum(a, b), np.maximum(a, b)
                pair = lo * count - lo * (lo + 1) // 2 + hi
                rows.append(graph_index * bins + pair)
                values.append(mass[left, i] * mass[right, j] / sizes[graph_index])
        columns = np.tile(np.arange(edges), len(rows))
        operator = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), columns)),
                                     shape=(n * bins, edges))
        operator.eliminate_zeros()
    p = np.asarray(operator.sum(axis=1)).reshape(n, bins)
    p[sizes == 0, -1] = 1.
    if count == 1:
        p[sizes > 0, 0] = 1.
    if np.any(p < 0.) or not np.allclose(p.sum(axis=1), 1., rtol=0., atol=1e-12):
        raise FloatingPointError('invalid edge composition')
    return Composition(operator, p)


def divergence(left, right, values, n):
    return np.bincount(left, values, minlength=n) - np.bincount(right, values, minlength=n)


def comparisons(W, p, x, edge_score, modes, *, diagnostics=False):
    """Compute V and c without division by overlap, even for tiny intersections."""
    coo = W.tocoo(copy=False)
    upper = coo.row < coo.col
    i, j, w = coo.row[upper], coo.col[upper], coo.data[upper]
    n = len(p)
    common = np.minimum(p[i], p[j])
    overlap = common.sum(axis=1)
    weighted = w * overlap
    upper_matrix = sparse.csr_matrix((weighted, (i, j)), shape=W.shape)
    V = (upper_matrix + upper_matrix.T).tocsr()
    V.eliminate_zeros()

    # Signed quantity rho_ij * b_ij in increasing graph-ID orientation.
    scaled = overlap * (edge_score[i] - edge_score[j]) - np.einsum('ij,ij->i', common, x[i] - x[j])
    # Equal compositions have b=0 exactly (§3.7). Avoid residual roundoff in that identity.
    scaled[np.all(p[i] == p[j], axis=1)] = 0.
    shared = divergence(i, j, w * scaled, n)
    corrections = {'shared': shared, 'overlap': np.zeros(n)}
    if 'reverse' in modes:
        corrections['reverse'] = -shared
    if 'half' in modes:
        corrections['half'] = .5 * shared
    if 'edge' in modes:
        corrections['edge'] = divergence(i, j, weighted * (edge_score[i] - edge_score[j]), n)
    if 'global' in modes:
        total_mass = p.sum(axis=0)
        pooled = np.divide((p * x).sum(axis=0), total_mass, out=np.zeros_like(total_mass),
                           where=total_mass > 0.)
        reference = p @ pooled
        corrections['global'] = divergence(i, j, weighted * (reference[i] - reference[j]), n)
    stats = {}
    if diagnostics:
        # Average |b| over positive-overlap pairs weighted by overlap.
        count = max(1, len(overlap))
        total = float(overlap.sum())
        stats = dict(mean_overlap=total / count,
                     zero_overlap_fraction=float(np.count_nonzero(overlap == 0.) / count),
                     mean_abs_offset=float(np.abs(scaled).sum() / total) if total else 0.,
                     positive_offset_fraction=float(np.count_nonzero(scaled > 0.) / count),
                     negative_offset_fraction=float(np.count_nonzero(scaled < 0.) / count))
    return V, corrections, stats
