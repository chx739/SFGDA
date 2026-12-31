"""Canonical deployment frames: one V6 model, orthonormal Q and already scaled U."""
from dataclasses import asdict, dataclass
import hashlib

import numpy as np

from .config import BASE_KEY, DIRECT_WIDTH, PARTITIONS, ROLE_ORDER, Config
from .legacy import grid, models


SCHEMA = 'SFGDA-v7-1'


@dataclass(frozen=True, slots=True, eq=False)
class Model:
    base: dict
    config: Config
    Q: np.ndarray
    U_scaled: np.ndarray


def _header(config, rank, base_bytes):
    """Identify the rules and bound every tensor dimension before decoding."""
    if type(config) is not Config or type(rank) is not int or type(base_bytes) is not int:
        raise ValueError('invalid structural model header')
    if config.feature in DIRECT_WIDTH:
        valid = rank == 1
    elif config.feature == 'full_I15':
        valid = rank == 15
    elif config.feature == 'random_Q':
        valid = rank == 2
    else:
        valid = 0 <= rank <= config.rank_cap
    if not valid or base_bytes <= 0:
        raise ValueError('invalid rank or base frame size')
    return dict(schema_version=SCHEMA, config=asdict(config), role_order=ROLE_ORDER,
                role_bins=PARTITIONS[config.bins], q_eff=rank, base_bytes=base_bytes)


def _check_arrays(model):
    rows, width = model.config.dimensions()
    q = model.Q
    u = model.U_scaled
    for arr in (q, u):
        if (type(arr) is not np.ndarray or arr.dtype != np.float64 or arr.dtype.metadata
                or arr.ndim != 2 or not arr.flags.c_contiguous or not np.isfinite(arr).all()):
            raise ValueError('expected finite contiguous float64 matrix')
    rank = q.shape[1]
    if q.shape != (rows, rank) or u.shape != (rank, width):
        raise ValueError('wrong role projection or coefficient dimensions')
    if not np.allclose(q.T @ q, np.eye(rank), atol=1e-10, rtol=0):
        raise ValueError('non-orthonormal projection')
    if model.config.feature in DIRECT_WIDTH or model.config.feature == 'full_I15':
        if not np.array_equal(q, np.eye(rows)):
            raise ValueError('direct control requires the identity projection')


def pack(model):
    """Encode exactly the deployable parameters, with independent inner and outer digests."""
    if type(model) is not Model or type(model.config) is not Config:
        raise ValueError('unexpected model')
    base = models.pack(model.base)
    if tuple(model.base['model_key']) != BASE_KEY:
        raise ValueError('V7 requires the V6 rank-22 base key')
    _check_arrays(model)
    header = _header(model.config, model.Q.shape[1], len(base))
    body = base + model.Q.astype('<f8', copy=False).tobytes() + model.U_scaled.astype('<f8', copy=False).tobytes()
    digest = hashlib.sha256(grid.ascii_json(header) + b'\n' + body).hexdigest()
    return grid.ascii_json(dict(header, integrity_manifest=digest)) + b'\n' + body


def unpack(raw, *, source, seed, config):
    """The trusted caller checks the external file pin and supplies the approved identity."""
    if type(raw) is not bytes or type(seed) is not int or type(source) is not str:
        raise ValueError('invalid delivery input')
    first, body = raw.split(b'\n', 1)
    header = grid.parse(first)
    if type(header) is not dict:
        raise ValueError('invalid metadata')
    rank = header.get('q_eff')
    length = header.get('base_bytes')
    expected = _header(config, rank, length)
    digest = hashlib.sha256(grid.ascii_json(expected) + b'\n' + body).hexdigest()
    if first != grid.ascii_json(dict(expected, integrity_manifest=digest)):
        raise ValueError('unexpected metadata, configuration or digest')
    rows, width = config.dimensions()
    if len(body) != length + 8 * rank * (rows + width):
        raise ValueError('unexpected delivery length')
    base = models.unpack(body[:length])
    if base['config'] != dict(source=source, seed=seed):
        raise ValueError('wrong source or seed')
    weights = np.frombuffer(body, dtype='<f8', offset=length)
    q = weights[:rows*rank].reshape(rows, rank)
    u = weights[rows*rank:].reshape(rank, width)
    model = Model(base, config, q, u)
    if pack(model) != raw:
        raise ValueError('noncanonical model')
    return model
