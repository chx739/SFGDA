"""Double precision graph-balanced logistic metric estimation."""
from functools import lru_cache
import math
from collections import deque
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq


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
    count = max(len(flat),1)
    F = flat.T @ flat / count
    # Resolve the retained directions before squaring the condition number.
    # Keep the full ascending Gram spectrum even for short or empty folds.
    _,singular,vt = np.linalg.svd(flat,full_matrices=False)
    values = singular[::-1]**2/count
    vals = np.pad(values,(flat.shape[1]-len(values),0))
    keep = values > tau*vals[-1]
    U = vt[::-1][keep].T
    return F, vals, U, U@U.T, (U/values[keep])@U.T


def traceless(U, identity):
    """Intersect the retained span with the trace hyperplane."""
    normal = identity@U
    norm2 = identity@identity
    if np.linalg.norm(normal)>1e-14*np.sqrt(norm2):
        U = U@np.linalg.svd(normal[None],full_matrices=True)[2][1:].T
    # Remove eigensolver and nullspace roundoff without dropping another axis.
    centered = U-np.outer(identity,identity@U)/norm2
    return np.linalg.qr(centered,mode='reduced')[0]


class ProjectionLimit(ArithmeticError):
    """The last affine iterate may still violate a spectral bound."""

    def __init__(self, iterate):
        super().__init__("Dykstra iteration limit")
        self.iterate = iterate


def feasible(x, identity, basis, low, high):
    alpha = (identity@x)/(identity@identity)
    delta = x-alpha*identity
    eig = np.linalg.eigvalsh(svec_inv(delta))
    return (abs(identity@delta)<1e-9
            and np.linalg.norm(delta-basis@(basis.T@delta))<1e-9
            and min(alpha,1.)+eig[0]>=low-1e-9
            and max(alpha,1.)+eig[-1]<=high+1e-9)


def contract(x, identity, basis, low, high):
    """Intersect the affine ray from I with both boxes, just inside the boundary."""
    alpha = (identity@x)/(identity@identity)
    delta = basis@(basis.T@(x-alpha*identity))
    eig = np.linalg.eigvalsh(svec_inv(delta))
    # Along this ray the two spectra are 1+t*(alpha-1+eig) and 1+t*eig.
    smallest = eig[0]+min(0.,alpha-1)
    largest = eig[-1]+max(0.,alpha-1)
    t = 1.
    if smallest<0:
        t = min(t,(1-low)/(-smallest))
    if largest>0:
        t = min(t,(high-1)/largest)
    result = identity+(t*(1-1e-12))*((alpha-1)*identity+delta)
    if not feasible(result,identity,basis,low,high):
        raise ArithmeticError("radial contraction infeasible")
    return result


def face_normal(x,v,bound,affine):
    """Newton solve for a rank-one spectral multiplier on the affine space.

    For M = X + lambda P(vv'), enforce Mv = bound*v. Eliminate lambda
    using the Rayleigh equality and solve the remaining tangent equations.
    """
    d = len(v)
    for _ in range(15):
        outer = svec(np.outer(v,v))
        a = affine(outer)
        norm2 = a@a
        lam = (bound-outer@x)/norm2
        candidate = x+lam*a
        lam += (bound-outer@candidate)/norm2
        shifted = svec_inv(x+lam*a)-bound*np.eye(d)
        tangent = np.linalg.qr(v[:,None],mode='complete')[0][:,1:]
        r = tangent.T@shifted@v
        if np.linalg.norm(r)<1e-17:
            return lam*outer
        T = np.column_stack([affine(svec((np.outer(v,u)+np.outer(u,v))/2))
                             for u in tangent.T])
        w = T.T@a
        jac = tangent.T@shifted@tangent+2*lam*(T.T@T-np.outer(w,w)/norm2)
        try:
            step = np.linalg.solve(jac,r)
        except np.linalg.LinAlgError:
            return None
        v = v-tangent@step
        v /= np.linalg.norm(v)
    return None


def project(x, identity, basis, low, high, probe=None):
    """Dykstra in Frobenius coordinates. The deployment box leaves trace free."""
    d = round(identity@identity)
    def affine(y):
        return identity*(identity@y/d)+basis@(basis.T@y)

    def box(y, centered):
        vals,V = np.linalg.eigh(svec_inv(y))
        shift = vals.mean()-1 if centered else 0.
        vals -= shift
        if vals.min() >= low and vals.max() <= high:
            return y
        if centered:
            # Project centered eigenvalues onto the capped simplex (sum=d).
            def excess(offset):
                return np.clip(vals-offset,low,high).sum()-d
            vals -= brentq(excess,vals.min()-high,vals.max()-low,xtol=1e-14)
        return svec((V*(np.clip(vals,low,high)+shift))@V.T)

    # Remove the orthogonal component first. It contributes only a constant
    # to squared distance on the retained affine space.
    # Center before projecting so small interior changes are not lost
    # when a steep logistic direction nearly cancels the identity.
    centered = affine(x-identity)
    if np.linalg.norm(centered)<min(1-low,high-1):
        return identity+centered
    x = affine(x)
    corrections = np.zeros((3,len(x)))
    vals,V = np.linalg.eigh(svec_inv(x))
    # If clipping every eigenvalue gives a scalar endpoint, that nearest
    # point of the fitted box also satisfies the affine and deployed sets.
    if vals[-1]<=low:
        return low*identity
    if vals[0]>=high:
        return high*identity
    for k,bound in ((0,low),(-1,high)):
        if (k==0 and vals[k]<low) or (k==-1 and vals[k]>high):
            dual = face_normal(x,V[:,k],bound,affine)
            if dual is not None:
                # Warm-start the full three-set Dykstra cycle. The invariant
                # x + sum(corrections) equals the affine input.
                corrections[0] = -dual
                corrections[2] = dual-affine(dual)
                x = x+affine(dual)
                break
    # Roundoff from adding a large dual correction can exceed the absolute
    # movement threshold. Keep the stationarity probe at full precision.
    tol = max(1e-12,min(1e-10,2*np.finfo(float).eps*np.linalg.norm(corrections)))
    if probe is not None:
        # Division by a short probe also amplifies projection roundoff.
        tol = min(tol,max(1e-15,probe*1e-11))
    for iteration in range(1,10001):
        movement = 0.
        for i,op in enumerate((lambda y:box(y,False),lambda y:box(y,True),affine)):
            y = x+corrections[i]
            new = op(y)
            corrections[i] = y-new
            movement = max(movement,np.linalg.norm(new-x))
            x = new
        if movement < tol:
            if feasible(x,identity,basis,low,high):
                return x
    raise ProjectionLimit(x)


def solve(D,ridge=.01,low=.1,high=10.,tau=.001):
    """Return fitted M, traceless update and the optimal scalar baseline."""
    _,spectrum,U,_,_ = geometry(D,tau)
    A = D.reshape(-1,D.shape[-1])
    I = np.eye(svec_inv(np.zeros(D.shape[-1])).shape[0])
    e = svec(I)
    B = traceless(U,e)
    if not U.size:
        return I,np.zeros_like(I),1.
    # Coalesce equal observations with their exact multiplicities. This
    # preserves graph-balanced means (including invalid zero rows) and avoids
    # accumulating cancellation error from repeated steep logistic terms.
    A,counts = np.unique(A,axis=0,return_counts=True)
    mass = counts/counts.sum()
    traces = A@e
    lo,hi = low,high
    for _ in range(60):
        mid = (lo+hi)/2
        if ridge*len(I)*(mid-1) > traces@(mass*expit(-mid*traces)):
            hi = mid
        else:
            lo = mid
    alpha0 = (lo+hi)/2
    # Work in displacements from I. Forming A@(e+x) directly can lose
    # small diagonal differences before multiplication by a steep row.
    x = (alpha0-1)*e
    V = np.column_stack((e/np.sqrt(len(I)),B))
    AV = A@V
    regularizer = ridge*np.eye(V.shape[1])

    def objective(y):
        return mass@np.logaddexp(0.,-(traces+A@y))+ridge/2*(y@y)

    def gradient(y):
        return ridge*y-A.T@(mass*expit(-(traces+A@y)))

    def projected(y,probe=None):
        if np.linalg.norm(y)<min(1-low,high-1):
            # Both boxes contain this ball. Avoid subtracting I again.
            return V@(V.T@y)
        return project(e+y,e,B,low,high,probe)-e

    def stationary(y,g):
        # A shorter step gives an upper bound on the unit-step residual
        # after scaling by 1/probe. Failed projections never certify a fit.
        initial = min(1.,1./max(1.,np.linalg.norm(g)))
        probe = initial
        while probe>=1e-12:
            try:
                displacement = y-projected(y-probe*g,probe)
            except ProjectionLimit:
                probe *= .5
                continue
            length = np.linalg.norm(displacement)
            if length<=probe*1e-8:
                return True
            # A short step amplifies normal roundoff at an active face.
            # Only retry with the unit step if the short certificate was
            # inconclusive. Never repeat a failed projection.
            if probe==initial and initial<1. and length<=1e-8:
                probe = 1.
                initial = 1.
                continue
            break
        return False

    def newton(y,g,value):
        logits = traces+A@y
        weights = mass*expit(logits)*expit(-logits)
        hessian = regularizer+(AV.T*weights)@AV
        try:
            direction = V@np.linalg.solve(hessian,-V.T@g)
        except np.linalg.LinAlgError:
            return None
        for k in range(12):
            try:
                candidate = projected(y+2.**(-k)*direction)
            except ProjectionLimit:
                continue
            move = candidate-y
            slope = g@move
            if slope>=0:
                continue
            trial_cost = objective(candidate)
            change = trial_cost-value
            if abs(change)<=8*np.finfo(float).eps*max(1.,value):
                # Compute log((1+exp(-new))/(1+exp(-old))) directly
                # when subtracting two costs loses the Newton decrement.
                shift = -A@move
                if np.max(np.abs(shift))<.5:
                    change = (mass@np.log1p(expit(-logits)*np.expm1(shift))
                              +ridge*(y+.5*move)@move)
            if change<=1e-4*slope:
                return candidate,trial_cost
        return None

    # svec is an isometry: the scalar coordinate has length sqrt(d)*alpha.
    # The logistic Hessian is bounded by Gram/4 in these coordinates.
    safe_step = 1/(ridge+.25*spectrum[-1])

    step = min(1/ridge,1.25*safe_step)
    grad,cost = gradient(x),objective(x)
    history = deque([cost],maxlen=10)
    interior = True
    for iteration in range(3000):
        if iteration==0 and (alpha0<=low or alpha0>=high) and stationary(x,grad):
            break
        # Projected Newton may not descend at an active face. Periodically
        # retry there while SPG handles the constrained tangent direction.
        trial = newton(x,grad,cost) if iteration%8==0 or interior else None
        if trial is not None:
            z,next_cost = trial
        else:
            # SPG with the Grippo-Lampariello-Lucidi nonmonotone reference.
            for attempt in range(64):
                try:
                    z = projected(x-step*grad)
                except ProjectionLimit:
                    step *= .5
                    continue
                next_cost = objective(z)
                if next_cost<=max(history)+1e-4*(grad@(z-x))+1e-14:
                    break
                step *= .5
            else:
                raise ArithmeticError("spectral line search failed")
        move = z-x
        if np.linalg.norm(move)<=1e-8 or abs(cost-next_cost)<=1e-12:
            if stationary(x,grad):
                break
        eig = np.linalg.eigvalsh(svec_inv(z))
        shift = -(z@e)/len(I)
        interior = (1+eig[0]+min(0.,shift)>low+1e-8 and
                    1+eig[-1]+max(0.,shift)<high-1e-8)
        next_grad = gradient(z)
        dg = next_grad-grad
        curvature = move@dg
        if curvature>0:
            step = np.clip((move@move)/curvature,safe_step,1/ridge)
        else:
            step = min(2*step,1/ridge)
        x,grad,cost = z,next_grad,next_cost
        history.append(cost)
    else:
        raise ArithmeticError("projected stationarity tolerance not reached")
    update = svec_inv(x)
    M = I+update
    delta = update-I*update.trace()/len(I)
    # Remove roundoff in the dependent diagonal without rescaling the metric.
    delta[-1,-1] = -np.trace(delta[:-1,:-1])
    v = svec(delta)
    if abs(delta.trace())>=1e-6 or np.linalg.norm(v-U@(U.T@v))>=1e-6:
        raise ArithmeticError("invalid retained update")
    for matrix in (M,I+delta):
        eig = np.linalg.eigvalsh(matrix)
        if eig.min()<low-1e-8 or eig.max()>high+1e-8:
            raise ArithmeticError("spectral violation")
    return M,delta,alpha0


def gate(g):
    return bool(len(g)>=2 and g.mean()>g.std(ddof=1)/np.sqrt(len(g)))


def rotate(D,valid,R,seed,rho):
    D = D*valid[...,None]
    folds = np.array_split(np.random.default_rng(seed).permutation(len(D)),3)
    I = np.eye(svec_inv(D[0,0]).shape[0])
    bar = np.tile(I,(len(D),1,1))
    raw = bar.copy()
    q = R[:,1]-R[:,0]
    residual,weak = np.zeros((2,len(D)))
    records = []
    for k in range(3):
        u,v,r = (folds[(k+j)%3] for j in range(3))
        _,_,U,P,inverse = geometry(D[u])
        M,delta,alpha0 = solve(D[u])
        def loss(matrix):
            return (valid[v]*np.logaddexp(0.,-D[v]@svec(matrix))).mean(1)
        gains = loss(alpha0*I)-loss(M)
        passed = gate(gains) and np.any(delta)
        if passed:
            bar[r] += delta
        raw[r] += rho*(M-I)
        residual[r] = np.linalg.norm(q[r]-q[r]@P,axis=1)/(np.linalg.norm(q[r],axis=1)+1e-12)
        weak[r] = np.sqrt(np.maximum(0,((q[r]@inverse)*q[r]).sum(1)))
        records.append(dict(rank=U.shape[1],passed=bool(passed),alpha0=alpha0,
                            metric=M.tolist(),gains=gains.tolist(),prediction=r.tolist()))
    return bar,I+rho*(bar-I),raw,residual.clip(0,1),weak,records
