"""End-to-end V7 source fitting and label-free, single-batch inference."""
import numpy as np

from sfgda._arrays import graph_ids
from . import encoding, propagation, solver
from .config import BASE_KEY, Config
from .legacy import adapt, ft, logreg_solver, models, prep
from .package import Model, pack


def _fit_base(x, c, y, spec, encoder, source, seed):
    """Fit only the rank-22 key and serialize with the original V6 whitelist."""
    alpha = ft.alpha(x, c)
    weights, intercept, log = logreg_solver.fit(np.hstack((x, alpha*c)), y, BASE_KEY[3])
    edge = dict(zip(models.SPEC['edge_spec_fields'], (*BASE_KEY, alpha), strict=True))
    base = dict(schema_version=models.SPEC['schema_version'], model_key=BASE_KEY,
                input_spec=spec, encoder_spec=encoder, rff_spec=models.RFF, edge_spec=edge,
                primal_w=weights[:x.shape[1]], primal_b=intercept,
                edge_svec_B=alpha*weights[x.shape[1]:], config=dict(source=source, seed=seed),
                sha256_manifest=None)
    return models.pack(base), dict(alpha=alpha, **log)


def _configs(values):
    values = tuple(values)
    if (not values or any(type(c) is not Config for c in values)
            or len(set(values)) != len(values)):
        raise ValueError('expected distinct registered configurations')
    return values


def _contexts(base, ids, x, c, t, roles, configs):
    """Same-source or same-target reuse only. Keep one graph and one role view at a time."""
    f0 = x @ base['primal_w'] + base['primal_b'] + c @ base['edge_svec_B']
    B = ft.unpack(base['edge_svec_B'].reshape(BASE_KEY[0], -1))
    graph_key = view_key = None
    for config in configs:
        graph = config.neighbors, config.ray_scale
        if graph != graph_key:
            op = propagation.build(ids, t, c, B, f0, *graph)
            graph_key = graph
        view = config.feature, config.bins, config.tau
        if view != view_key:
            J, C = roles.variant(*view)
            view_key = view
        # Independent solver counters keep each receipt invariant to the other fits.
        yield config, f0, J, C, propagation.Operator(op.W, op.gamma, op.rho)


def iter_source_fits(graphs, labels, configs, seed=0, *, kind=prep.CATEGORICAL, source='source'):
    """Yield (deliverable model, source-only receipt) for each configuration in order."""
    configs = _configs(configs)
    if type(seed) is not int or seed not in range(5) or type(source) is not str or not source:
        raise ValueError('expected a source identifier and a registered seed')
    graphs = list(graphs)
    ids = graph_ids([g.gid for g in graphs])
    y = np.asarray(labels)
    if (np.ma.is_masked(labels) or y.shape != ids.shape or y.dtype.kind not in 'biuf'
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError('one binary label per source graph, both classes required')
    order = np.argsort(ids)
    ids, y = ids[order], y[order].astype(np.int64)
    graphs = [graphs[i] for i in order]
    spec = prep.fit(graphs, kind)
    extra = any(k.feature == 'extra_global_18_groups' for k in configs)
    x, c, t, encoder, roles = encoding.encode(graphs, spec, seed, extra=extra)
    base_raw, base_log = _fit_base(x, c, y, spec, encoder, source, seed)
    base = models.unpack(base_raw)
    for cfg, f0, J, C, op in _contexts(base, ids, x, c, t, roles, configs):
        q, u, diagnostics = solver.fit(
            J, C, roles.active, x[:, :4096], f0, y, op, feature=cfg.feature,
            rank_cap=cfg.rank_cap, lambda_R=cfg.lambda_R,
            direction_prop_weight=cfg.direction_prop_weight,
            fit_prop_weight=cfg.fit_prop_weight, seed=seed)
        model = Model(models.unpack(base_raw), cfg, q.copy(order='C'), u.copy(order='C'))
        pack(model)
        yield model, dict(base=base_log, residual=diagnostics, propagation=op.diagnostics())


def fit_source_with_diagnostics(graphs, labels, seed=0, *, kind=prep.CATEGORICAL,
                                source='source', config=Config()):
    """Return a fitted model and its separate convergence receipt."""
    return next(iter_source_fits(graphs, labels, (config,), seed, kind=kind, source=source))


def fit_source(graphs, labels, seed=0, *, kind=prep.CATEGORICAL, source='source', config=Config()):
    """Fit one approved configuration with labels in the caller's input order."""
    model, _ = fit_source_with_diagnostics(graphs, labels, seed, kind=kind, source=source,
                                           config=config)
    return model


def _predict(model, ids, f0, J, C, op, controls):
    # W and gamma are already fixed by f0. Count positives before propagating full f.
    f = f0 + solver.correction(J, C, model.Q, model.U_scaled)
    g = op.forward(f)
    hard, tied = adapt.decision(f, g, ids, 'fixed_k0')
    output = dict(f0=f0, f=f, g=g, fixed_count=hard, f_zero=f >= 0., zero_thresh=g >= 0.)
    if controls:
        g0 = op.forward(f0)
        output['g0'] = g0
        output['base_fixed_count'] = adapt.decision(f0, g0, ids, 'fixed_k0')[0]
        output['rank_g0_count_f'] = adapt.decision(f, g0, ids, 'fixed_k0')[0]
        output['rank_g_count_f0'] = adapt.decision(f0, g, ids, 'fixed_k0')[0]
    return output, dict(**op.diagnostics(), k0_tie=tied, base_k0=int((f0 >= 0.).sum()))


def iter_target_predictions(fitted, target_graphs, *, controls=False):
    """Predict each delivered model independently, reusing only the common frozen base."""
    fitted = tuple(fitted)
    configs = _configs(model.config for model in fitted)
    base = fitted[0].base
    raw = models.pack(base)
    for model in fitted:
        pack(model)
        if models.pack(model.base) != raw:
            raise ValueError('incompatible frozen bases')
    graphs = list(target_graphs)
    ids = graph_ids([g.gid for g in graphs])
    order = np.argsort(ids)
    restore = np.argsort(order)
    graphs = [graphs[i] for i in order]
    extra = any(k.feature == 'extra_global_18_groups' for k in configs)
    x, c, t, _, roles = encoding.encode(graphs, base['input_spec'], base['config']['seed'],
                                        base['encoder_spec'], extra=extra)
    sorted_ids = ids[order]
    contexts = _contexts(base, sorted_ids, x, c, t, roles, configs)
    for model, (_, f0, J, C, op) in zip(fitted, contexts, strict=True):
        arrays, diagnostics = _predict(model, sorted_ids, f0, J, C, op, controls)
        result = {key: values[restore] for key, values in arrays.items()}
        yield dict(result, ids=ids.copy(), scores=result['g'],
                   k0=int(result['fixed_count'].sum()), diagnostics=diagnostics)


def predict_target(model, target_graphs, *, controls=False):
    """Return continuous g for ROC-AUC and the fixed-count hard decisions in input order."""
    return next(iter_target_predictions((model,), target_graphs, controls=controls))
