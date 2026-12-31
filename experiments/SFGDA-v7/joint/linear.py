"""Float64 Newton solves for historical V5/V6 edge models.

The only shared state is the lower triangle of X @ X.T for the very same
source design across its penalties. No warm starts, subsampling or CG stopping
rule. The historical kernels evaluate gradients, Newton residuals, refinement
and Armijo changes against the original features, including the intercept.
"""
import math

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import dsyrk


FAILURES = {
    'invalid Newton direction': 'direction',
    'Armijo exhausted': 'line_search',
    'Newton update cap': 'iteration_cap',
}


def prefer_gram(n, p):
    # Dominating cost per step: n³ / 3 versus n p² + p³ / 3.
    return n**3 < 3*n*p**2 + p**3


def _direction(solver, X, gram, w, r, a, gw, gb, grad_inf, lam):
    # B = diag(a) X. Factor I + B B.T / lam, using only the lower triangle.
    matrix = np.multiply(gram, a[:, None], order='F')
    matrix *= a[None, :]
    matrix /= lam
    matrix.flat[::len(a)+1] += 1.
    solver.finite(matrix)
    L = cholesky(matrix, lower=True, overwrite_a=True, check_finite=False)
    B = a[:, None]*X

    def triangular(rhs, transpose=False):
        return solve_triangular(L, rhs, lower=True, trans='T' if transpose else 'N',
                                check_finite=False)

    q = triangular(a)
    t = triangular(r/a - B @ w)
    qq = q @ q
    db = float(q @ t / qq)
    dw = w + B.T @ triangular(t - q*db, True) / lam

    def correct(rw, rb):
        z = triangular((B @ rw) / lam)
        ddb = float((rb - q @ z) / qq)
        return (rw - B.T @ triangular(z + q*ddb, True)) / lam, ddb

    dw, db = solver._refine(B, a, gw, gb, dw, db, correct, lam)
    slope = float(gw @ dw + gb*db)
    solver.finite(dw, db, slope)
    residual = solver.block_residual(B, a, dw, db, gw, gb, lam)[2] / max(1., grad_inf)
    if slope <= 0. or residual > 1e-6:
        raise ArithmeticError('invalid Newton direction')
    return dw, db, slope, residual


def _fit(solver, X, y, lam, gram, halvings):
    w, b = np.zeros(X.shape[1]), 0.
    signs = 1. - 2.*y
    peak = 0.
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        for updates in range(solver.MAX_UPDATES+1):
            u, r, a, gw, gb = solver.gradient(X, signs, w, b, lam)
            norm = float(max(np.max(np.abs(gw)), abs(gb)))
            if norm <= solver.TOL:
                value = float(np.logaddexp(0., u).sum() + 0.5*lam*(w @ w))
                solver.finite(value)
                return w, float(b), dict(updates=updates, grad_inf=norm, max_block_residual=peak,
                                         objective=value, halvings=halvings, branch='woodbury')
            if updates == solver.MAX_UPDATES:
                break
            dw, db, slope, residual = _direction(solver, X, gram, w, r, a, gw, gb, norm, lam)
            peak = max(peak, residual)
            for j in range(31):
                rate = 2.**(-j)
                step = -rate*dw
                d = signs*(X @ step - rate*db)
                change = solver.loss_change(u, d, w, step, lam)
                if math.isfinite(change) and change <= -1e-4*rate*slope:
                    w += step
                    b -= rate*db
                    halvings.append(j)
                    break
            else:
                raise ArithmeticError('Armijo exhausted')
    raise ArithmeticError('Newton update cap')


def fit_group(solver, X, y, keys, native_keys):
    """One fixed design, one or more penalties. Never reuse a partial solve."""
    X = np.asarray(X, dtype=np.float64, order='C')
    y = np.asarray(y)
    if (X.ndim != 2 or not min(X.shape) or y.shape != (len(X),)
            or not np.array_equal(np.unique(y), [0, 1]) or not keys
            or any(key[:3] != keys[0][:3] for key in keys)):
        raise ValueError('invalid fixed-design fit group')
    solver.finite(X)
    gram = None
    for key in keys:
        lam = float(key[3])
        if not 0. < lam < math.inf:
            raise ValueError('invalid penalty')
        fallback = None
        if key not in native_keys and prefer_gram(*X.shape):
            halvings = []
            try:
                if gram is None:
                    # X.T is a Fortran-contiguous view. DSYRK reads the same
                    # scaled and concatenated columns as the native solver.
                    gram = dsyrk(1., X.T, trans=1, lower=1)
                    solver.finite(gram)
                w, b, log = _fit(solver, X, y, lam, gram, halvings)
            except (np.linalg.LinAlgError, ArithmeticError) as exc:
                gram = None
                # Fixed diagnostics only. Never persist exception text or arrays.
                reason = 'factorization' if isinstance(exc, np.linalg.LinAlgError) else 'arithmetic'
                fallback = dict(error=type(exc).__name__, updates=len(halvings),
                                reason=FAILURES.get(str(exc), reason))
            else:
                yield key, w, b, dict(**log, backend='gram', fallback=None)
                continue
        # A numerical failure starts a full native solve from zero. Native
        # failures propagate. Release the cache before allocating native H.
        gram = None
        w, b, log = solver.fit(X, y, lam)
        yield key, w, b, dict(**log, backend='native', fallback=fallback)
