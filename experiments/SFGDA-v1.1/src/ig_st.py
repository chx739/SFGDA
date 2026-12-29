"""Full-shard information maximization with frozen initial gates."""
import numpy as np
import torch
from scipy.special import expit


def weights(variant,residual,m0,mgeo,seed):
    u = np.exp(-2*residual)*(.2+.8*(np.sign(m0)==np.sign(mgeo)))
    if variant.startswith('ttbn_im_uniform'):
        return np.ones_like(u)
    if variant=='ctrl_conf_gate_im':
        return np.abs(2*expit(m0)-1)
    if variant=='ctrl_random_gate_im':
        return np.random.default_rng(seed).permutation(u)
    if variant=='ctrl_reverse_gate_im':
        order = np.argsort(u,kind='stable')
        reverse = np.empty_like(u)
        reverse[order] = u[order[::-1]]
        return reverse
    return u


def adapt(model,batch,metric,gate):
    model.eval().requires_grad_(False)
    for module in model.modules():
        if isinstance(module,torch.nn.BatchNorm1d):
            module.requires_grad_(True)
    model.proj_head.requires_grad_(True)
    if model.base is not None:
        model.base.requires_grad_(True)
    model.W.requires_grad_(True)
    phi = [p for p in model.parameters() if p.requires_grad]
    anchor = [p.detach().clone() for p in phi]
    opt = torch.optim.Adam(phi,lr=.001)
    u = model.W.new_tensor(gate)
    M = model.W.new_tensor(metric)

    def entropy(p):
        return -(p*p.clamp_min(1e-30).log()).sum(-1)

    for _ in range(20):
        opt.zero_grad()
        p = model(batch,M)[0].softmax(1)
        loss = u@entropy(p)/(u.sum()+1e-12)-entropy(p.mean(0))
        loss = loss+.05*sum((p-q).square().sum() for p,q in zip(phi,anchor))
        loss.backward()
        opt.step()
    with torch.no_grad():
        return model(batch,M)[0].double().cpu().numpy()
