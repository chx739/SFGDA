"""R2 modified Newton solve with an unpenalized intercept and explicit L2 penalty."""
import math
from itertools import chain

import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.linalg import cholesky, solve_triangular


TOL = 1e-10
MAX_UPDATES = 100


def finite(*xs):
    if not all(np.isfinite(x).all() for x in xs):
        raise FloatingPointError('nonfinite Newton quantity')


def sigma_pos(x):
    return np.exp(-np.logaddexp(0., -x))


def gradient(X, signs, w, b, lam):
    z = X @ w + b
    u = signs*z
    r = signs*sigma_pos(u)
    gw, gb = X.T @ r + lam*w, float(r.sum())
    finite(z, w, b, gw, gb)
    h = np.exp(-np.logaddexp(0., -z)-np.logaddexp(0., z))
    return u, r, np.sqrt(np.maximum(h, 1e-14)), gw, gb


def block_residual(B, a, dw, db, gw, gb, lam):
    """Return g - H_mod step without forming another Gram matrix."""
    v = B @ dw + a*db
    rw = gw - (lam*dw + B.T @ v)
    rb = gb - float(a @ v)
    finite(rw, rb)
    return rw, rb, float(max(np.max(np.abs(rw)), abs(rb)))


def _refine(B, a, gw, gb, dw, db, solve, lam):
    """Keep the current step unless a finite correction strictly reduces its residual."""
    rw, rb, residual = block_residual(B, a, dw, db, gw, gb, lam)
    for _ in range(2):
        if residual == 0.:
            break
        try:
            ddw, ddb = solve(rw, rb)
            cw, cb = dw+ddw, db+ddb
            finite(cw, cb)
            rw, rb, candidate = block_residual(B, a, cw, cb, gw, gb, lam)
        except FloatingPointError:
            break
        if candidate >= residual:
            break
        dw, db, residual = cw, cb, candidate
    return dw, db


def primal(B, a, gw, gb, lam):
    p = B.shape[1]
    H = np.zeros((p+1, p+1), order="F")
    for start in range(0, len(a), 2048):
        block = B[start:start+2048]
        aug = np.column_stack((block, a[start:start+2048]))
        H = dsyrk(1., aug.T, beta=1., c=H, lower=1, overwrite_c=1)
    H[np.arange(p), np.arange(p)] += lam
    L = cholesky(H, lower=True, overwrite_a=True)

    def solve(rw, rb):
        t = solve_triangular(L, np.append(rw, rb), lower=True)
        step = solve_triangular(L, t, lower=True, trans='T')
        return step[:-1], float(step[-1])

    dw, db = solve(gw, gb)
    return _refine(B, a, gw, gb, dw, db, solve, lam)


def woodbury(B, a, r, w, gw, gb, lam):
    M = B @ B.T
    M /= lam
    M.flat[::len(a)+1] += 1.
    L = cholesky(M, lower=True)
    t = r/a - B @ w
    q = solve_triangular(L, a, lower=True)
    tt = solve_triangular(L, t, lower=True)
    qq = q @ q
    db = float(q @ tt / qq)
    dual = solve_triangular(L, tt - q*db, lower=True, trans='T')
    dw = w + B.T @ dual / lam

    def correct(rw, rb):
        # The residual is a general right-hand side, independent of the current w.
        p_vec = (B @ rw) / lam
        yv = solve_triangular(L, p_vec, lower=True)
        ddb = float((rb - q @ yv) / qq)
        d_dual = solve_triangular(L, yv + q*ddb, lower=True, trans='T')
        return (rw - B.T @ d_dual) / lam, ddb

    return _refine(B, a, gw, gb, dw, db, correct, lam)


def direction(X, w, r, a, gw, gb, grad_inf, lam):
    B = a[:, None]*X
    if X.shape[1] <= X.shape[0]:
        dw, db = primal(B, a, gw, gb, lam)
    else:
        dw, db = woodbury(B, a, r, w, gw, gb, lam)
    slope = float(gw @ dw + gb*db)
    finite(dw, db, slope)
    _, _, residual = block_residual(B, a, dw, db, gw, gb, lam)
    rel = residual/max(1., grad_inf)
    if slope <= 0 or rel > 1e-6:
        raise ArithmeticError(f'invalid Newton direction {slope=}, {rel=}')
    return dw, db, slope, rel


def neumaier(terms):
    value = correction = 0.
    for term in terms:
        x = float(term)
        new = value+x
        correction += (value-new)+x if abs(value) >= abs(x) else (x-new)+value
        value = new
    return value+correction


def loss_change(u, d, w, step, lam):
    small = np.abs(d) < 0.5
    delta = np.empty_like(u)
    delta[small] = np.log1p(sigma_pos(u[small])*np.expm1(d[small]))
    large = u[~small]
    delta[~small] = np.logaddexp(0., large+d[~small])-np.logaddexp(0., large)
    penalty = lam * np.dot(step, w+0.5*step)
    return neumaier(chain(delta, (penalty,)))


def fit(X, y, lam):
    if not math.isfinite(lam) or lam <= 0:
        raise ValueError("positive lambda required")
    X = np.asarray(X, dtype=np.float64, order='C')
    y = np.asarray(y)
    if (X.ndim != 2 or min(X.shape) == 0 or y.shape != (len(X),)
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError('nonempty features and both source classes required')
    finite(X)
    signs = 1. - 2.*y
    w, b = np.zeros(X.shape[1]), 0.
    max_residual = 0.
    halvings = []
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        for updates in range(MAX_UPDATES+1):
            u, r, a, gw, gb = gradient(X, signs, w, b, lam)
            grad_inf = float(max(np.max(np.abs(gw)), abs(gb)))
            if grad_inf <= TOL:
                loss = float(np.logaddexp(0., u).sum() + 0.5*lam*(w @ w))
                finite(loss)
                return w.copy(), float(b), dict(
                    updates=updates, grad_inf=grad_inf, max_block_residual=max_residual,
                    objective=loss, halvings=halvings,
                    branch='primal' if X.shape[1] <= len(X) else 'woodbury')
            if updates == MAX_UPDATES:
                break
            dw, db, slope, residual = direction(X, w, r, a, gw, gb, grad_inf, lam)
            max_residual = max(max_residual, residual)
            for j in range(31):
                alpha = 2.**(-j)
                step = -alpha*dw
                d = signs*(X @ step-alpha*db)
                change = loss_change(u, d, w, step, lam)
                if math.isfinite(change) and change <= -1e-4*alpha*slope:
                    w += step
                    b -= alpha*db
                    halvings.append(j)
                    break
            else:
                raise ArithmeticError(f'Armijo exhausted at {updates=}, {grad_inf=}')
    raise ArithmeticError(f'Newton did not converge after {updates} updates, {grad_inf=}')
