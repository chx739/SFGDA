"""Auxiliary heads. No dual coefficient, training design or label leaves the provider."""
from hashlib import sha256
import math

import numpy as np

from src.config import Config
from src.legacy import grid
from src.package import unpack


MAIN = Config()
# Order of (phi exponent, C exponent). Direct features are means in every head.
HEADS = ((0., 0.), (.5, .5), (1., 1.), (.5, 0.))


def load_base(raw, source, seed):
    return unpack(raw, source=source, seed=seed, config=MAIN)


def _format(model, raw):
    width = 8848 + 2 * model.base['input_spec']['input_dim']
    header = dict(schema='SFGDA-v7.1-aux-R1', parent_sha256=sha256(raw).hexdigest(),
                  identity=model.base['config'], exponents=HEADS, dtype='<f8', width=width,
                  design='v7-floor-phi-C-direct-rms-ridge-0.1',
                  record=['w', 'b', 's_phi', 's_C', 's_direct'],
                  size=['log_n_mean', 'effective_std', 'beta', 'intercept'])
    return header, width


def _frame(header, body):
    digest = sha256(grid.ascii_json(header) + b'\n' + body).hexdigest()
    return grid.ascii_json(dict(header, sha256_manifest=digest)) + b'\n' + body


def decode(raw, model, base_raw):
    """Recreate the entire expected header, including field order, before decoding."""
    if type(raw) is not bytes:
        raise ValueError('expected an auxiliary byte frame')
    header, width = _format(model, base_raw)
    _, body = raw.split(b'\n', 1)
    if len(body) != 8 * (4 * (width + 4) + 4) or _frame(header, body) != raw:
        raise ValueError('wrong auxiliary schema, parent, identity, layout or digest')
    values = np.frombuffer(body, dtype='<f8')
    records = values[:-4].reshape(4, width+4)
    size = values[-4:]
    if (not np.isfinite(values).all() or np.any(records[:, -3:] < 1e-6)
            or size[0] < 0. or size[1] < .25):
        raise ValueError('invalid auxiliary parameters')
    return records, size


def validate_aux(aux_raw, base_raw, source, seed):
    decode(aux_raw, load_base(base_raw, source, seed), base_raw)


def design(engine, blocks, sizes, exponents, scales=None):
    """Create a fresh bounded design, in (phi, global C, direct) order."""
    torch = engine.torch
    n = len(sizes)
    z = torch.empty((n, sum(x.shape[1] for x in blocks)), dtype=torch.float64,
                    device=engine.device)
    values, offset = [], 0
    for j, (x, power) in enumerate(zip(blocks, (*exponents, 0.), strict=True)):
        block = z[:, offset:offset+x.shape[1]]
        offset += x.shape[1]
        block.copy_(engine.tensor(x))
        if power:
            block.div_(engine.tensor(sizes ** power)[:, None])
        if scales is None:
            # Frobenius norm is sqrt(sum_i ||B_i||^2).
            scale = max(1e-6, float(torch.linalg.vector_norm(block)) / math.sqrt(n))
        else:
            scale = float(scales[j])
        if not 1e-6 <= scale < math.inf:
            raise FloatingPointError('invalid block RMS')
        block.div_(scale)
        values.append(scale)
    return z, np.array(values)


def ridge(engine, z, y):
    """Consume a fresh design matrix. Both the Gram and the Cholesky solve stay on device."""
    torch = engine.torch
    labels = engine.tensor(y)
    with engine.timed():
        center = z.mean(dim=0)
        z.sub_(center)
        average = labels.mean()
        yc = labels - average
        gram = engine.product('gram', z, z.T)
        gram.diagonal().add_(.1)
        lower, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if int(info) != 0 or lower.device != engine.device:
            raise ArithmeticError('ridge Cholesky factorization failed')
        dual = torch.cholesky_solve(yc[:, None], lower)[:, 0]
        if dual.device != engine.device:
            raise ArithmeticError('unexpected ridge solve device')
        error = engine.product('residual', gram, dual) - yc
        residual = float(error.abs().max()) / max(1., float(yc.abs().max()))
        if not 0. <= residual <= 1e-7:
            raise ArithmeticError('ridge relative residual exceeds tolerance')
        w = engine.product('ridge_w', z.T, dual)
        b = average - engine.product('intercept', center, w)
    return w.cpu().numpy(), float(b), residual


def _size_x(sizes, mu, sigma):
    return np.clip((np.log(sizes) - mu) / sigma, -4., 4.)


def size_fit(engine, sizes, y):
    """Damped Newton on mean BCE + .01 beta² with an unpenalized intercept."""
    torch = engine.torch
    log_n = np.log(sizes)
    mu, std = float(log_n.mean()), max(.25, float(log_n.std()))
    x = engine.tensor(_size_x(sizes, mu, std))
    labels = engine.tensor(y)
    fraction = float(y.mean())
    theta = engine.tensor([math.log(fraction / (1. - fraction)), 0.])

    def loss(t):
        z = t[0] + t[1]*x
        return ((z.clamp_min(0.) - labels*z + torch.log1p(torch.exp(-z.abs()))).mean()
                + .01*t[1].square())

    with engine.timed():
        for step in range(101):
            p = torch.sigmoid(theta[0] + theta[1]*x)
            diff = p - labels
            g = torch.stack((diff.mean(), (diff*x).mean() + .02*theta[1]))
            grad = float(g.abs().max())
            if not math.isfinite(grad):
                raise ArithmeticError('nonfinite logistic gradient')
            if grad <= 1e-7:
                b, beta = theta.tolist()
                return np.array([mu, std, beta, b]), grad, step
            if step == 100:
                break
            d = p*(1. - p)
            aa, ab, bb = d.mean(), (d*x).mean(), (d*x*x).mean() + .02
            # Exact 2x2 solve on the same device, slope penalty included in bb.
            determinant = aa*bb - ab*ab
            if not 0. < float(determinant) < math.inf:
                raise ArithmeticError('invalid size Hessian')
            delta = torch.stack((bb*g[0]-ab*g[1], aa*g[1]-ab*g[0])) / determinant
            old = loss(theta)
            descent = engine.product('size_newton', g, delta)
            if not 0. < float(descent) < math.inf:
                raise ArithmeticError('size fit has no finite descent direction')
            for half in range(41):
                alpha = 2. ** (-half)
                trial = theta - alpha*delta
                new = loss(trial)
                if not math.isfinite(float(new)):
                    raise ArithmeticError('nonfinite size loss')
                if new <= old - 1e-4 * alpha * descent:
                    theta = trial
                    break
            else:
                raise ArithmeticError('size line search failed')
    raise ArithmeticError('size fit failed to meet the registered gradient tolerance')


def fit(engine, model, base_raw, blocks, sizes, y):
    header, width = _format(model, base_raw)
    records = np.empty((4, width+4))
    residuals = []
    for i, exponents in enumerate(HEADS):
        z, scales = design(engine, blocks, sizes, exponents)
        w, b, residual = ridge(engine, z, y)
        del z
        records[i] = np.concatenate((w, [b], scales))
        residuals.append(residual)
    size, grad, steps = size_fit(engine, sizes, y)
    body = records.astype('<f8', copy=False).tobytes() + size.astype('<f8', copy=False).tobytes()
    raw = _frame(header, body)
    decode(raw, model, base_raw)
    return raw, dict(fits=5, ridge_residuals=residuals, size_grad_inf=grad, size_steps=steps)


def predict_heads(engine, heads, blocks, sizes):
    records, size = heads
    probabilities = []
    for row, exponents in zip(records, HEADS, strict=True):
        z, _ = design(engine, blocks, sizes, exponents, row[-3:])
        w = engine.tensor(row[:-4])
        with engine.timed():
            out = engine.product('auxiliary', z, w) + float(row[-4])
        del z
        scores = out.cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError('nonfinite auxiliary scores')
        probabilities.append(np.clip(scores, .01, .99))
    mu, sigma, beta, b = size
    x = engine.tensor(_size_x(sizes, mu, sigma))
    logits = float(b) + float(beta)*x
    if not engine.torch.isfinite(logits).all():
        raise FloatingPointError('nonfinite size scores')
    return np.stack(probabilities), engine.torch.sigmoid(logits).cpu().numpy()
