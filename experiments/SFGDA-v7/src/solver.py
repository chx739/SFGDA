"""Source-only role selection, convex residual fit and frozen score evaluation."""
from itertools import chain
import math

import numpy as np
from scipy.optimize import minimize
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import expit

from .config import DIRECT_WIDTH

BLOCK = 32


def _blocks(n):
    for start in range(0, n, BLOCK):
        yield slice(start, min(start + BLOCK, n))


def _statistics(J, C, residual, variance_axes):
    """Chan's centered block merge for H=JC. Only a small tile of H is resident."""
    n, pairs, _ = J.shape
    average = np.zeros((pairs, C.shape[-1]))
    signal = np.zeros_like(average)
    scatter = np.zeros((pairs, pairs)) if variance_axes else None
    total = 0.
    for sl in _blocks(n):
        batch = J[sl] @ C[sl]
        signal += np.einsum('n,npd->pd', residual[sl], batch)
        center = batch.mean(axis=0)
        shift = center - average
        batch -= center
        factor = sl.start * len(batch) / sl.stop
        total += np.sum(batch * batch) + factor * np.sum(shift * shift)
        if variance_axes:
            scatter += np.sum(batch @ batch.swapaxes(1, 2), axis=0) + factor * (shift @ shift.T)
        average += shift * (len(batch) / sl.stop)
    if not np.isfinite(total) or not np.isfinite(signal).all():
        raise FloatingPointError('nonfinite role moments')
    return total / n, signal, scatter


def _canonical(vectors):
    """Resolve column sign by the first numerically nonzero coordinate."""
    for v in vectors.T:
        first = np.flatnonzero(np.abs(v) > 1e-12)[0]
        if v[first] < 0.:
            v *= -1.
    return vectors


def _leading(values, vectors, cap):
    count = int(np.count_nonzero(values > 1e-10 * max(1., values[0])))
    q = min(count, cap)
    result = vectors[:, :q].copy()
    if 0 < q < count and values[q-1] == values[q]:
        # Break a tie crossing the cutoff using projected standard axes in role order.
        tied = np.flatnonzero(values == values[q])
        block = vectors[:, tied]
        start = int(tied[0])
        cursor = start
        for row in block:
            vector = block @ row
            earlier = result[:, start:cursor]
            vector -= earlier @ (earlier.T @ vector)
            norm = np.linalg.norm(vector)
            if norm > 1e-12:
                result[:, cursor] = vector / norm
                cursor += 1
            if cursor == q:
                break
        if cursor != q:
            raise ArithmeticError('could not resolve tied singular space')
    return _canonical(result)


def _basis(signal, scatter, feature, cap, seed):
    pairs = len(signal)
    if feature in DIRECT_WIDTH or feature == 'full_I15':
        return np.eye(pairs)
    if feature == 'random_Q':
        rng = np.random.Generator(np.random.PCG64(seed * 10007 + 7901))
        vectors, _ = np.linalg.qr(rng.standard_normal((pairs, cap)))
        return _canonical(vectors)
    if feature == 'variance_Q':
        active = scatter.diagonal() > 0.
    elif feature in ('gradient', 'weighted_moments', 'global_center'):
        active = np.any(signal != 0., axis=1)
    else:
        raise ValueError('unknown residual feature')
    if not active.any():
        return np.empty((pairs, 0))
    if feature == 'variance_Q':
        values, vectors = np.linalg.eigh(scatter[np.ix_(active, active)])
        selected = _leading(values[::-1], vectors[:, ::-1], cap)
    else:
        vectors, values, _ = np.linalg.svd(signal[active], full_matrices=False)
        selected = _leading(values, vectors, cap)
    # Numerically enforce the exact absence of unsupported roles.
    basis = np.zeros((pairs, selected.shape[1]))
    basis[active] = selected
    return basis


def correction(J, C, Q, U_scaled):
    """Evaluate frozen beta-folded weights. Deployment never estimates a new scale."""
    if Q.shape[0] != J.shape[1] or U_scaled.shape != (Q.shape[1], C.shape[2]):
        raise ValueError('invalid residual coefficients')
    result = np.zeros(len(J))
    if Q.shape[1]:
        for sl in _blocks(len(J)):
            projected = (Q.T @ J[sl]) @ C[sl]
            result[sl] = np.einsum('nqd,qd->n', projected, U_scaled)
    if not np.isfinite(result).all():
        raise FloatingPointError('nonfinite score correction')
    return result


class Design:
    """Retain only rank-one/two projected columns. Full-rank controls use blocks."""

    def __init__(self, J, C, Q, beta):
        self.width = Q.shape[1] * C.shape[2]
        self.C = C
        self.left = beta * (Q.T @ J)
        self.matrix = None
        if Q.shape[1] <= 2:
            self.matrix = np.empty((len(J), self.width))
            for sl in _blocks(len(J)):
                self.matrix[sl] = self._tile(sl)

    def _tile(self, sl):
        return (self.left[sl] @ self.C[sl]).reshape(sl.stop - sl.start, self.width)

    def apply(self, vector):
        if self.matrix is not None:
            return self.matrix @ vector
        out = np.empty(len(self.C))
        for sl in _blocks(len(self.C)):
            out[sl] = self._tile(sl) @ vector
        return out

    def transpose(self, vector):
        if self.matrix is not None:
            return self.matrix.T @ vector
        out = np.zeros(self.width)
        for sl in _blocks(len(self.C)):
            out += self._tile(sl).T @ vector[sl]
        return out


def _directional_solve(action, x):
    """Keep tiny Newton RHSs out of the absolute-tolerance regime of S and S.T."""
    peak = float(np.max(np.abs(x)))
    if 0. < peak < 1.:
        # Homogeneity of the frozen operator. Power-of-two scaling is exact and
        # brings both the forward infinity norm and the adjoint 1-norm above 1.
        shift = 1 - math.frexp(peak)[1]
        return np.ldexp(action(np.ldexp(x, shift)), -shift)
    return action(x)


def _logistic_change(z, d):
    """Elementwise softplus(z + d) - softplus(z) for signed margins."""
    small = np.abs(d) < .5
    out = np.empty_like(d)
    out[small] = np.log1p(expit(z[small]) * np.expm1(d[small]))
    if not small.all():
        a, step = z[~small], d[~small]
        b = a + step
        # On the positive tail separate the linear term, even if a + step == a.
        linear = (a > 0.) & (b > 0.)
        sign = np.where(linear, -1., 1.)
        out[~small] = np.where(linear, step, 0.) + (
            np.logaddexp(0., sign * b) - np.logaddexp(0., sign * a))
    return out


class Objective:
    """Sum logistic losses with fixed offsets, one coefficient vector, no intercept."""

    def __init__(self, design, operator, f0, y, ridge, prop_weight):
        self.design = design
        self.operator = operator
        self.f0 = f0
        self.sign = 1. - 2. * y
        self.ridge = ridge
        self.weight = prop_weight

    def __call__(self, u):
        f = self.f0 + self.design.apply(u)
        raw = self.sign * f
        value = (1. - self.weight) * np.logaddexp(0., raw).sum()
        residual = (1. - self.weight) * self.sign * expit(raw)
        if self.weight:
            propagated = self.sign * self.operator.forward(f)
            value += self.weight * np.logaddexp(0., propagated).sum()
            residual += self.weight * self.operator.transpose(self.sign * expit(propagated))
        value += .5 * self.ridge * (u @ u)
        gradient = self.design.transpose(residual) + self.ridge * u
        if not np.isfinite(value) or not np.isfinite(gradient).all():
            raise FloatingPointError('nonfinite logistic objective')
        return float(value), gradient

    def loss_change(self, u, step):
        """Armijo difference for the actual representable coefficient step."""
        f = self.f0 + self.design.apply(u)
        df = self.design.apply(step)
        raw = (1. - self.weight) * _logistic_change(self.sign * f, self.sign * df)
        propagated = ()
        if self.weight:
            # Subtracting two independently stopped solves can swamp the step.
            g = self.operator.forward(f)
            dg = _directional_solve(self.operator.forward, df)
            propagated = self.weight * _logistic_change(self.sign * g, self.sign * dg)
        return math.fsum(chain(raw, propagated, self.ridge * u * step,
                               .5 * self.ridge * step * step))

    def hessian(self, u):
        """Cache the two diagonal curvature vectors once per outer Newton step."""
        f = self.f0 + self.design.apply(u)
        raw = (1. - self.weight) * expit(f) * expit(-f)
        if self.weight:
            g = self.operator.forward(f)
            propagated = self.weight * expit(g) * expit(-g)

        def multiply(v):
            change = self.design.apply(v)
            out = raw * change
            if self.weight:
                dg = _directional_solve(self.operator.forward, change)
                out += _directional_solve(self.operator.transpose, propagated * dg)
            return self.design.transpose(out) + self.ridge * v

        return LinearOperator((len(u), len(u)), matvec=multiply, dtype=np.float64)


def _newton(objective, u, tolerance, *, lbfgs_steps=0):
    """Inexact Newton-CG with explicit descent, backtracking and gradient checks."""
    value, gradient = objective(u)
    for step in range(31):
        grad_inf = float(np.max(np.abs(gradient)))
        if grad_inf <= tolerance:
            return u, step
        state = (f'lbfgs={lbfgs_steps} newton={step} grad_inf={grad_inf:.12g} '
                 f'grad_tol={tolerance:.12g} loss={value:.12g}')
        if step == 30:
            raise ArithmeticError(f'residual fit failed gradient tolerance {state}')
        direction, status = cg(objective.hessian(u), -gradient, rtol=1e-4, atol=0., maxiter=200)
        slope = float(direction @ gradient)
        state += f' cg_status={status} slope={slope:.12g}'
        if status < 0 or not np.isfinite(slope) or slope >= 0.:
            raise ArithmeticError(f'invalid Newton-CG direction {state}')
        for halving in range(31):
            alpha = 2. ** -halving
            candidate = u + alpha * direction
            displacement = candidate - u
            change = objective.loss_change(u, displacement)
            bound = 1e-4 * alpha * slope
            if not math.isfinite(change):
                raise FloatingPointError(f'nonfinite Armijo change {state} halvings={halving}')
            if change < 0. and change <= bound and displacement @ gradient < 0.:
                # Always recompute the full objective and analytic gradient from
                # the new coefficients, never accumulate predicted changes.
                u = candidate
                value, gradient = objective(u)
                break
        else:
            raise ArithmeticError(f'residual Armijo search failed {state} halvings={halving} '
                                  f'change={change:.12g} bound={bound:.12g}')


def _minimize(objective):
    u = np.zeros(objective.design.width)
    initial, gradient = objective(u)
    tolerance = 1e-7 * max(1., float(np.max(np.abs(gradient), initial=0.)))
    lbfgs_steps = newton_steps = 0
    method = 'rank_zero' if not len(u) else 'stationary'
    if np.max(np.abs(gradient), initial=0.) > tolerance:
        result = minimize(objective, u, method='L-BFGS-B', jac=True, options={
            'maxiter': 400, 'maxcor': 20, 'maxls': 40, 'ftol': 0., 'gtol': tolerance,
        })
        lbfgs_steps = int(result.nit)
        u = result.x.copy()
        method = 'lbfgs'
        _, gradient = objective(u)
        if np.max(np.abs(gradient)) > tolerance:
            u, newton_steps = _newton(objective, u, tolerance, lbfgs_steps=lbfgs_steps)
            method = 'lbfgs+newton_cg'
    final, gradient = objective(u)
    residual = float(np.max(np.abs(gradient), initial=0.))
    if residual > tolerance or final > initial + 1e-12 * max(1., initial):
        raise ArithmeticError(f'residual fit did not pass final checks lbfgs={lbfgs_steps} '
                              f'newton={newton_steps} grad_inf={residual:.12g} '
                              f'grad_tol={tolerance:.12g} initial={initial:.12g} loss={final:.12g}')
    return u, dict(objective_initial=initial, objective=final, grad_inf=residual,
                   grad_tol=tolerance, lbfgs_iterations=lbfgs_steps,
                   newton_iterations=newton_steps, method=method)


def fit(J, C, active, phi, f0, y, operator, *, feature='gradient', rank_cap=2,
        lambda_R=4., direction_prop_weight=.5, fit_prop_weight=.5, seed=0):
    """Estimate source scale and role directions, then fit the residual once."""
    active, f0, y = map(np.asarray, (active, f0, y))
    n = len(J)
    if (n == 0 or J.ndim != 3 or C.ndim != 3 or len(C) != n or J.shape[2] != C.shape[1]
            or phi.ndim != 2 or len(phi) != n or phi.shape[1] < 4096
            or active.shape != (n,) or np.any(active < 0) or not np.isfinite(active).all()
            or y.shape != (n,) or not np.array_equal(np.unique(y), [0, 1])
            or f0.shape != (n,) or not np.isfinite(f0).all()
            or lambda_R not in (1., 4., 16.) or rank_cap not in (1, 2)
            or direction_prop_weight not in (0., .5) or fit_prop_weight not in (0., .5)):
        raise ValueError('invalid source fit inputs')
    sign = 1. - 2. * y
    residual = -(1. - direction_prop_weight) * sign * expit(sign * f0)
    if direction_prop_weight:
        g0 = operator.forward(f0)
        residual -= direction_prop_weight * operator.transpose(sign * expit(sign * g0))

    variance, signal, scatter = _statistics(J, C, residual, feature == 'variance_Q')
    scale = max(1., float(np.median(active))) / 2.
    node = phi[:, :4096]
    beta = scale * math.sqrt((1. + np.var(node, axis=0).sum() / 4.) /
                             (1. + scale * scale * variance))
    if not np.isfinite(beta) or beta <= 0.:
        raise FloatingPointError('invalid source scale')
    Q = _basis(beta * signal, scatter, feature, rank_cap, seed)
    design = Design(J, C, Q, beta)
    objective = Objective(design, operator, f0, y, lambda_R, fit_prop_weight)
    u, evidence = _minimize(objective)
    scaled = beta * u.reshape(Q.shape[1], C.shape[2])
    if not np.isfinite(scaled).all():
        raise FloatingPointError('nonfinite delivery weights')
    return np.ascontiguousarray(Q), scaled, dict(q_eff=Q.shape[1], beta=beta, **evidence)
