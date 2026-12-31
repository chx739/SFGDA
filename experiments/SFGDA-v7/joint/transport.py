"""Exact score ordering, blind replay and sealed historical predictions. No label API."""
import hashlib

import numpy as np
from scipy import sparse

from sfgda._arrays import graph_ids, read_npz, write_npz
from historical import v4
from joint_roster import (CORNERS, FROZEN, GROUPS, HIST, PIN, RAW_TRACKS, ROW, ROWS,
                          TRACK, TRACKS, V4_NATIVE, v7)


T = len(TRACKS)
M = len(HIST)
FOUR = GROUPS['v4']
TRACK_INDEX = np.asarray([TRACK[k] for k in HIST], dtype=np.int32)
FROZEN_INDEX = np.asarray([TRACK[FROZEN[k]] for k in HIST], dtype=np.int32)
RAW_INDEX = np.asarray(RAW_TRACKS, dtype=np.int32)
EXPECTED_PIN = np.frombuffer(bytes.fromhex(PIN), dtype=np.uint8)
FIELDS = ('ids', 'roster_sha256', 'track_index', 'rank', 'first', 'score_sha256', 'hard', 'k0',
          'raw_index', 'raw', 'diffusion', 'v4_indptr', 'v4_indices', 'v4_weights', 'v4_gain')


def _digest(row):
    return np.frombuffer(hashlib.sha256(row.astype('<f8', copy=False).tobytes()).digest(), np.uint8)


def _dtype(n):
    if not 0 < n < 2**32:
        raise ValueError('unsupported prediction length')
    return np.uint16 if n < 65535 else np.uint32


def dense(score):
    """0-based increasing dense ranks. first == number of grades means all negative."""
    if score.ndim != 1 or score.dtype != np.float64 or not np.isfinite(score).all():
        raise ValueError('expected a finite float64 score vector')
    dtype = _dtype(len(score))
    values, inverse = np.unique(score, return_inverse=True)
    r = inverse.reshape(-1).astype(dtype)
    first = int(np.searchsorted(values, 0.))
    if (not np.all(values[1:] > values[:-1]) or not np.array_equal(values[r], score)
            or not np.array_equal(r >= first, score >= 0.)):
        raise ArithmeticError('lossy rank transport')
    return r, first


def v4_rows(ids, f, g, W, base, params, corners):
    """Rebuild native cuts plus the four new, independently fitted QP heads."""
    if set(corners) != set(CORNERS):
        raise ValueError('wrong corner keys')
    out, _ = v4.decisions(f, g, W, ids, base['cut_theta'], params, base['config']['seed'], 1)
    hard = np.empty((len(FOUR), len(ids)), np.uint8)
    gain = np.empty(len(FOUR))
    if not np.array_equal(out['names'], v4.DEV):
        raise ValueError('unexpected V4 readouts')
    for i, name in enumerate(FOUR):
        key = ROWS[name].key
        if key in V4_NATIVE:
            j = v4.DEV.index(V4_NATIVE[key])
            hard[i], gain[i] = out['hard'][j], out['pred_gain'][j]
            if not np.array_equal(out['scores'][j], f if key == (v4.FROZEN,) else g):
                raise ValueError('altered V4 continuous score')
        else:
            pred = v4.cut.predict(f, g, W, corners[key], alpha=float(key[1]))
            hard[i], gain[i] = pred['hard'], pred['predicted_gain']
    return hard, gain


def _prefix(mask, rank, k, *, whole=False):
    """Check (-score, gid) in linear time on already increasing gids."""
    if np.count_nonzero(mask) != k:
        raise ValueError('wrong positive count')
    if k == 0 or k == len(rank):
        return
    selected = mask.astype(bool)
    lo, hi = rank[selected].min(), rank[~selected].max()
    if lo < hi:
        raise ValueError('wrong ranking')
    if lo == hi:
        tied = mask[rank == lo]
        if whole or np.any(tied[1:] > tied[:-1]):
            raise ValueError('incorrect boundary tie')


def _replay(z, hard):
    rank, first, k0 = z['rank'], z['first'], z['k0']
    counts = np.count_nonzero(rank >= first[:, None], axis=1)
    if not np.array_equal(k0, counts[FROZEN_INDEX]):
        raise ValueError('changed frozen positive count')
    for name in HIST:
        row = ROWS[name]
        i, t = ROW[name], TRACK[name]
        if row.version == 'v4' and row.key != (v4.FROZEN,):
            stable = row.key == (v4.STABLE,)
            k = int(k0[i]) if stable else int(hard[i].sum())
            _prefix(hard[i], rank[t], k, whole=not stable)
            if row.key[0] == 'cut' and abs(k-int(counts[t])) > int(float(row.key[1])*hard.shape[1]):
                raise ValueError('cut outside the registered QP radius')
        elif row.key[-1] == 'fixed_k0':
            _prefix(hard[i], rank[t], int(k0[i]))
        elif not np.array_equal(hard[i], rank[t] >= first[t]):
            raise ValueError('changed zero-threshold decision')


def _stats(z, pin):
    return dict(prediction=pin, rows=M, tracks=T, raw_tracks=len(RAW_TRACKS), n=len(z['ids']),
                max_iterations=int(z['diffusion'][:, 2].max()),
                max_residual=float(z['diffusion'][:, 3].max()))


def _shape(z, ids):
    n, edges = len(ids), z['v4_weights'].size
    dtype = _dtype(n)
    shapes = dict(ids=(np.int64, (n,)), roster_sha256=(np.uint8, (32,)),
                  track_index=(np.int32, (M,)), rank=(dtype, (T, n)), first=(dtype, (T,)),
                  score_sha256=(np.uint8, (T, 32)), hard=(np.uint8, (M, (n+7)//8)),
                  k0=(dtype, (M,)), raw_index=(np.int32, (len(RAW_TRACKS),)),
                  raw=(np.float64, (len(RAW_TRACKS), n)), diffusion=(np.float64, (T, 4)),
                  v4_indptr=(np.int64, (n+1,)), v4_indices=(np.int32, (edges,)),
                  v4_weights=(np.float64, (edges,)), v4_gain=(np.float64, (len(FOUR),)))
    for field, (dt, shape) in shapes.items():
        a = z[field]
        if a.dtype != dt or a.shape != shape or (a.dtype.kind == 'f' and not np.isfinite(a).all()):
            raise ValueError(f'invalid prediction field {field}')
    if (not np.array_equal(z['ids'], graph_ids(ids)) or np.any(np.diff(z['ids']) <= 0)
            or not np.array_equal(z['roster_sha256'], EXPECTED_PIN)
            or not np.array_equal(z['track_index'], TRACK_INDEX)
            or not np.array_equal(z['raw_index'], RAW_INDEX) or z['rank'].max() >= n
            or z['first'].max() > n or edges > 20*n
            or (n % 8 and np.any(z['hard'][:, -1] >> (n % 8)))):
        raise ValueError('invalid score layout, order or padding bits')
    hard = np.unpackbits(z['hard'], axis=1, count=n, bitorder='little')
    by_track = dict(zip(RAW_TRACKS, z['raw'], strict=True))
    return hard, {k: by_track[TRACK[k]] for k in HIST if TRACK[k] in by_track}


def _validate(z, ids):
    hard, raw = _shape(z, ids)
    for t, r in enumerate(z['rank']):
        widths = np.bincount(r.astype(np.int64, copy=False))
        if not widths.all() or z['first'][t] > len(widths):
            raise ValueError('missing or invalid dense grade')
    for t, score in zip(RAW_TRACKS, z['raw'], strict=True):
        r, first = dense(score)
        if (not np.array_equal(z['score_sha256'][t], _digest(score))
                or first != z['first'][t] or not np.array_equal(r, z['rank'][t])):
            raise ValueError('changed raw track')
    gamma, rho, steps, residual = z['diffusion'].T
    frozen = np.zeros(T, bool)
    frozen[FROZEN_INDEX] = True
    if (not np.all(z['diffusion'][frozen] == [-1., -1., 0., 0.])
            or np.any(gamma[~frozen] < 0) or np.any(gamma > 4)
            or np.any((rho < 0) & (rho != -1)) or np.any(rho > 2)
            or np.any(steps != np.floor(steps)) or np.any(steps < 0) or np.any(steps > 500)
            or np.any(residual < 0) or np.any(residual > 1e-12)):
        raise ValueError('invalid propagation evidence')
    _replay(z, hard)
    return hard, raw


def _matrix(z):
    n = len(z['ids'])
    ptr, col, values = z['v4_indptr'], z['v4_indices'], z['v4_weights']
    if (ptr[0] != 0 or ptr[-1] != len(col) or np.any(ptr < 0) or np.any(ptr > len(col))
            or np.any(np.diff(ptr) < 0) or np.any(col < 0) or np.any(col >= n)
            or np.any(values <= 0)):
        raise ValueError('invalid V4 CSR')
    W = sparse.csr_matrix((values, col, ptr), shape=(n, n))
    canonical = W.copy()
    canonical.sum_duplicates()
    if canonical.nnz != W.nnz or canonical.diagonal().any() or (canonical != canonical.T).nnz:
        raise ValueError('invalid V4 graph')
    return W


def save(path, ids, scores, hard, diffusion, W, gain):
    n = len(ids)
    if (scores.shape != (T, n) or scores.dtype != np.float64 or hard.shape != (M, n)
            or hard.dtype != np.uint8 or np.any(hard > 1)):
        raise ValueError('incomplete predictions')
    r, first = np.empty((T, n), _dtype(n)), np.empty(T, _dtype(n))
    hashes = np.empty((T, 32), np.uint8)
    for t, score in enumerate(scores):
        r[t], first[t] = dense(score)
        hashes[t] = _digest(score)
    # Keep the original summation order, even if CSR columns are unsorted.
    if not sparse.isspmatrix_csr(W) or W.shape != (n, n):
        raise ValueError('unexpected V4 affinity')
    k0 = np.count_nonzero(scores >= 0., axis=1)[FROZEN_INDEX].astype(_dtype(n))
    z = dict(ids=ids, roster_sha256=EXPECTED_PIN, track_index=TRACK_INDEX, rank=r, first=first,
             score_sha256=hashes, hard=np.packbits(hard, axis=1, bitorder='little'), k0=k0,
             raw_index=RAW_INDEX, raw=scores[RAW_INDEX], diffusion=diffusion,
             v4_indptr=W.indptr.astype(np.int64), v4_indices=W.indices.astype(np.int32),
             v4_weights=W.data, v4_gain=gain)
    restored, _ = _validate(z, ids)
    if not np.array_equal(restored, hard):
        raise ValueError('lossy decisions')
    return _stats(z, write_npz(path, **z))


def _anchors(z, hard, raw, anchors):
    if set(anchors) != set(v7.ANCHORS):
        raise ValueError('missing parent V6 reference')
    for name, (scores, labels) in anchors.items():
        t = TRACK[name]
        r, first = dense(scores)
        if (not np.array_equal(hard[ROW[name]], labels) or not np.array_equal(z['rank'][t], r)
                or z['first'][t] != first
                or not np.allclose(raw[name], scores, rtol=1e-10, atol=1e-10)):
            raise ValueError(f'inconsistent parent V6 reference {name}')


def verify(path, gid, models, pin, anchors=None):
    """Label-free coordinator. Recreate all 22 V4 cut decisions from the sealed graph."""
    z = read_npz(path, pin, FIELDS)
    hard, raw = _validate(z, gid)
    if anchors is not None:
        _anchors(z, hard, raw, anchors)
    W = _matrix(z)
    f, g = raw['V4-0003'], raw['V4-0012']
    restored, _ = v4.base.smooth(W, f)
    if (not np.array_equal(f, raw['V31-0005']) or not np.array_equal(g, raw['V31-0021'])
            or not np.array_equal(g, restored)):
        raise ValueError('changed V4 ranking or graph')
    rows, gains = v4_rows(z['ids'], f, g, W, *models[1:4])
    if (not np.array_equal(rows, hard[[ROW[k] for k in FOUR]])
            or not np.array_equal(gains, z['v4_gain'])):
        raise ValueError('changed V4 cut or gain')
    return _stats(z, pin)


def load(path, gid, pin):
    """Scorer reads only a sealed archive by its external freeze pin."""
    z = read_npz(path, pin, FIELDS)
    hard, raw = _shape(z, gid)
    return z['rank'], hard, raw
