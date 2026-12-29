"""Use observed-first orientation throughout. None consumes an attempt."""
from itertools import combinations
import torch
from .model import potential


def attempts(edges, K, rng):
    existing = set(edges)
    for _ in range(K):
        if len(edges) >= 2:
            (i, j), (k, l) = rng.sample(edges, 2)
            if rng.randrange(2):
                k, l = l, k
            if (len({i,j,k,l}) == 4 and tuple(sorted((i,l))) not in existing
                    and tuple(sorted((k,j))) not in existing):
                yield i,j,k,l
                continue
        yield None


def shortcut(z, t):
    i,j,k,l = t
    B = torch.outer(z[i]-z[k], z[j]-z[l])
    return (B+B.T)/2


def design(model, x, edges, z, phi, K, rng, control='full', counts=None):
    cache, rows, valid = {}, [], []
    existing = set(edges)
    other = control in ('ctrl_random_nonedge', 'ctrl_masked_edge')
    if other:
        missing = [e for e in combinations(range(len(x)), 2) if e not in existing]
        trials = [(rng.choice(edges), rng.choice(missing)) if edges and missing else None
                  for _ in range(K)]
    else:
        trials = attempts(edges, K, rng)
    for t in trials:
        valid.append(t is not None)
        if t is None:
            rows.append(torch.zeros_like(phi))
            continue
        if model.shortcut:
            rows.append(shortcut(z, t))
            continue
        if other:
            pos, neg = t
            candidate = existing - {pos}
            if control == 'ctrl_random_nonedge':
                candidate.add(neg)
            key = tuple(sorted(candidate))
        else:
            key = swapped(existing, t)
        if key not in cache:
            candidate_edges = edges.candidate(key) if model.edge_dim else key
            _, coords, pairs = model.coordinates(x, candidate_edges)
            cache[key] = coords if control == 'ctrl_masked_edge' else potential(coords, pairs)
        if control == 'ctrl_masked_edge':
            def distance(e):
                delta = cache[key][e[0]] - cache[key][e[1]]
                return torch.outer(delta, delta)
            rows.append((distance(neg)-distance(pos))/2)
        else:
            rows.append(phi-cache[key])
    if counts is not None:
        counts.append(dict(original=1, counterfactual=len(cache), attempts=K,
                           valid=sum(valid), total=1+len(cache)))
    return torch.stack(rows), z.new_tensor(valid)


def swapped(existing, t):
    i,j,k,l = t
    candidate = existing - {tuple(sorted(e)) for e in ((i,j),(k,l))}
    candidate.update(tuple(sorted(e)) for e in ((i,l),(k,j)))
    return tuple(sorted(candidate))


def training_batch(model, batch, rng, K=4):
    """Pack unique alternatives once and gather all K signed trace differences."""
    from .model import batch_forward
    graphs = list(batch)
    trials, valid = [], []
    offset = 0
    if not model.plain:
        for idx, (x, edges) in enumerate(batch):
            cache = {}
            existing = set(edges)
            for t in attempts(edges, K, rng):
                valid.append(t is not None)
                if model.shortcut:
                    trials.append([offset+j for j in (t or (0,0,0,0))])
                elif t is None:
                    trials.append(idx)
                else:
                    key = swapped(existing, t)
                    if key not in cache:
                        cache[key] = len(graphs)
                        graphs.append((x, edges.candidate(key) if model.edge_dim else key))
                    trials.append(cache[key])
            offset += len(x)
    logits, z, phi = batch_forward(model, graphs, len(batch))
    if model.plain:
        return logits, logits.new_zeros(())
    ids = torch.tensor(trials, device=z.device)
    if model.shortcut:
        i,j,k,l = ids.T
        trace = ((z[i]-z[k])*(z[j]-z[l])).sum(1)
    else:
        trace = phi[:len(batch),None] - phi[ids.view(-1,K)]
    structural = torch.nn.functional.softplus(-trace.reshape(-1))
    return logits, (structural*z.new_tensor(valid)).mean()
