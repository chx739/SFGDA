"""Double precision graph-balanced logistic metric estimation."""
from functools import lru_cache
import math
import numpy as np
from scipy.special import expit


@lru_cache(None)
def indices(d):
    i,j = np.triu_indices(d)
    return i,j,np.where(i == j, 1., np.sqrt(2.))


def svec(M):
    i,j,w = indices(M.shape[-1])
    return M[..., i,j]*w


def svec_inv(v):
    d = (math.isqrt(1+8*v.shape[-1])-1)//2
    i,j,w = indices(d)
    M = np.empty((*v.shape[:-1], d,d))
    M[...,i,j] = M[...,j,i] = v/w
    return M


def geometry(D, tau=.001):
    flat = D.reshape(-1, D.shape[-1])
    F = flat.T @ flat / max(len(flat), 1)
    vals, U = np.linalg.eigh(F)
    keep = vals > tau*vals[-1]
    U = U[:, keep]
    return F, vals, U, U@U.T, (U/vals[keep])@U.T


def project(x, origin, U, low, high):
    """Dykstra with affine and spectral correction terms."""
    p = q = np.zeros_like(x)
    for _ in range(20000):
        y = origin + U @ (U.T @ (x+p-origin))
        p = x+p-y
        vals, V = np.linalg.eigh(svec_inv(y+q))
        new = svec((V*vals.clip(low, high))@V.T)
        q = y+q-new
        if max(np.linalg.norm(new-x), np.linalg.norm(y-new)) < 1e-13:
            return y
        x = new
    raise ArithmeticError("Dykstra failed to converge")


def solve(D, variant='full', ridge=.01, tau=.001, low=.1, high=10.):
    _, _, U, _, _ = geometry(D, tau)
    d = svec_inv(np.zeros(D.shape[-1])).shape[0]
    origin = svec(np.eye(d))
    if variant == 'unit' or not U.size:
        return np.eye(d)
    if variant in ('scalar', 'diagonal'):
        # Intersect the retained directions with the requested linear space.
        allowed = (np.diag(origin) if variant == 'diagonal'
                   else np.outer(origin, origin)/d)
        _, values, right = np.linalg.svd(U-allowed@U, full_matrices=False)
        U = U @ right[values < 1e-10].T
        if not U.size:
            return np.eye(d)
    elif variant != 'full':
        raise ValueError(variant)
    X = D.reshape(-1, len(origin))
    n = len(X)
    X = X[np.any(X, axis=1)]
    A, b = X@U, X@origin

    def objective(a):
        return np.logaddexp(0., -b-A@a).sum()/n + ridge*(a@a)/2

    def gradient(a):
        return ridge*a - A.T@expit(-b-A@a)/n

    a = np.zeros(U.shape[1])
    step = 1.
    for _ in range(10000):
        g = gradient(a)
        f = objective(a)
        while step > 1e-16:
            y = project(origin+U@(a-step*g), origin, U, low, high)
            trial = U.T@(y-origin)
            delta = trial-a
            if np.linalg.norm(delta) < 1e-8*step or objective(trial) <= f + .0001*(delta@g) + 1e-14:
                break
            step /= 2
        else:
            raise ArithmeticError("Armijo failed")
        a = trial
        if np.linalg.norm(delta)/step < 1e-8:
            m = origin+U@a
            M = svec_inv(m)
            eig = np.linalg.eigvalsh(M)
            if not (low-1e-9 <= eig[0] <= eig[-1] <= high+1e-9
                    and np.linalg.norm((np.eye(len(m))-U@U.T)@(svec(M)-origin)) < 1e-9):
                raise ArithmeticError("infeasible metric")
            return M
        step = min(1/ridge, (delta@delta)/max(delta@(gradient(a)-g), 1e-30))
    raise ArithmeticError("metric solver failed to converge")


def gate(g):
    return bool(len(g) >= 2 and g.mean() > g.std(ddof=1)/np.sqrt(len(g)))


def haar_orthogonal(rng, d):
    Q, R = np.linalg.qr(rng.normal(size=(d, d)))
    return Q * np.where(np.diag(R) < 0, -1., 1.)


def rotate(D, valid, responses, seed, variant='full'):
    """D includes zero rows for invalid attempts. responses has shape [n,2,p]."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(D)), 3)
    delta = np.zeros(responses.shape[:2])
    records, per_graph = [], [None]*len(D)
    I = np.eye(svec_inv(D[0,0]).shape[0])
    for k in range(3):
        u,v,r = (folds[(k+j)%3] for j in range(3))
        _, spectrum, U, P, inverse = geometry(D[u])
        randomize = variant == 'ctrl_random_rot_metric'
        M = solve(D[u], 'full' if randomize else variant)
        if randomize:
            Q = haar_orthogonal(rng, len(I))
            M = Q.T@M@Q if U.size else I
        def loss(matrix):
            return (valid[v]*np.logaddexp(0., -D[v]@svec(matrix))).mean(1)
        g = loss(I)-loss(M)
        passed = gate(g)
        constrained = variant in ('scalar', 'diagonal')
        identity = bool(np.allclose(M, I, atol=1e-10, rtol=0))
        records.append(dict(constrained_identity=constrained and identity,
                            effective_identity=identity or not passed,
                            rank=U.shape[1], spectrum=spectrum.tolist(), metric=M.tolist(),
                            g_bar=float(g.mean()) if len(g) else None, passed=passed,
                            gains=g.tolist(), check=v.tolist()))
        if passed:
            delta[r] = responses[r]@svec(M-I)
        for idx in r:
            q = responses[idx,1]-responses[idx,0]
            per_graph[idx] = dict(fold=k, residual=float(np.linalg.norm(q-P@q)),
                                  weak=float(np.sqrt(max(q@inverse@q, 0))),
                                  valid_rate=float(valid[idx].mean()))
    return delta, dict(folds=records, graphs=per_graph,
                       pass_rate=sum(f['passed'] for f in records)/3)
