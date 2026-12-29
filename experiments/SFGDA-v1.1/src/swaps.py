"""Use observed-first orientation throughout. None consumes an attempt."""
import torch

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

def swapped(existing, t):
    i,j,k,l = t
    candidate = existing - {tuple(sorted(e)) for e in ((i,j),(k,l))}
    candidate.update(tuple(sorted(e)) for e in ((i,l),(k,j)))
    return tuple(sorted(candidate))


def design(graphs,z,rng,K=64):
    offset = 0
    trials,valid = [],[]
    for x,edges in graphs:
        for t in attempts(edges,K,rng):
            valid.append(t is not None)
            trials.append([offset+j for j in (t or (0,0,0,0))])
        offset += len(x)
    i,j,k,l = torch.tensor(trials,device=z.device).T
    B = (z[i]-z[k])[:,:,None]*(z[j]-z[l])[:,None,:]
    return ((B+B.transpose(1,2))/2).reshape(len(graphs),K,z.size(1),z.size(1)), z.new_tensor(valid).view(-1,K)
