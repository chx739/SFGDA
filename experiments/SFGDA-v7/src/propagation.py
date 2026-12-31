"""Frozen ordinary diffusion and its adjoint on one source or target batch."""
import numpy as np
from scipy import sparse

from .legacy import adapt, ft


class Operator:
    """The base predictor fixes W and gamma before the residual fit."""

    def __init__(self, W, gamma, rho=0.):
        self.W = sparse.csr_matrix(W, dtype=np.float64, copy=True)
        self.W.sum_duplicates()
        self.W.eliminate_zeros()
        n = self.W.shape[0]
        if (not n or self.W.shape != (n, n) or not np.isfinite(self.W.data).all()
                or np.any(self.W.data < 0.) or self.W.diagonal().any()
                or (self.W != self.W.T).nnz or not 0. <= gamma <= 3. or not 0. <= rho <= 2.):
            raise ValueError('invalid ordinary diffusion')
        self.degree = np.asarray(self.W.sum(axis=1)).ravel()
        if not np.isfinite(self.degree).all():
            raise FloatingPointError('nonfinite degree')
        self.gamma, self.rho = float(gamma), float(rho)
        self.isolated = self.degree == 0.
        transition = self.W.copy()
        transition.data /= np.repeat(self.degree, np.diff(self.W.indptr))
        transition += sparse.diags(self.isolated.astype(np.float64))
        self.adjoint = transition.T.tocsr()
        self.iterations = self.transpose_iterations = 0
        self.residual = self.transpose_residual = 0.

    def _vector(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != self.degree.shape or not np.isfinite(x).all():
            raise ValueError('a finite score per graph is required')
        return x

    def forward(self, x):
        """Use the same arithmetic and stopping rule as the V6 ordinary anchor."""
        x = self._vector(x)
        values, steps, residuals = adapt.solve(
            self.W, self.degree, x, np.zeros((len(x), 1)), np.array([self.gamma]))
        self.iterations = max(self.iterations, int(steps[0]))
        self.residual = max(self.residual, float(residuals[0]))
        return values[:, 0]

    def transpose(self, x):
        """Solve [(1+gamma)I-gamma T.T]v=x, checking the unscaled 1-norm residual."""
        x = self._vector(x)
        current = x.copy()
        scale = max(1., np.linalg.norm(x, 1))
        for step in range(501):
            rhs = x + self.gamma * (self.adjoint @ current)
            residual = np.linalg.norm(rhs - (1. + self.gamma) * current, 1) / scale
            if not np.isfinite(residual):
                raise FloatingPointError('nonfinite transpose residual')
            if residual <= 1e-12:
                self.transpose_iterations = max(self.transpose_iterations, step)
                self.transpose_residual = max(self.transpose_residual, float(residual))
                return current
            if step < 500:
                current = rhs / (1. + self.gamma)
                current[self.isolated] = x[self.isolated]
        raise ArithmeticError('transpose diffusion did not converge')

    def diagnostics(self):
        """Maximum iteration counts and relative residuals over calls on this batch."""
        return dict(gamma=self.gamma, rho=self.rho, iterations=self.iterations,
                    residual=self.residual, transpose_iterations=self.transpose_iterations,
                    transpose_residual=self.transpose_residual)


def build(ids, t, c, B, f0, neighbors=10, ray_scale=2.):
    """Use only base RFF and spectral features for the joint neighborhood."""
    if (neighbors not in (5, 10, 15) or ray_scale not in (1., 2., 4.)
            or np.shape(f0) != (len(ids),) or not np.isfinite(f0).all()):
        raise ValueError('invalid base scores or affinity configuration')
    relation, _ = adapt.bridge(c, B)
    relation /= np.sqrt(1. + np.sum(relation ** 2, axis=1, keepdims=True))
    embedding = ft.unit(np.hstack((t, relation)))
    W = adapt.affinity(adapt.neighbors(embedding, ids), neighbors)
    degree = np.asarray(W.sum(axis=1)).ravel()
    rho = adapt.rayleigh(W, np.asarray(f0, dtype=np.float64), degree)
    gamma = np.clip(ray_scale * rho / max(1. - .5 * rho, .25), 0., 3.)
    return Operator(W, gamma, rho)
