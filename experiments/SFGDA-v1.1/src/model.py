"""Disconnected batches with node BN and graph BN calibrated in forward order."""
import torch
from torch import nn
from torch.nn import functional as F
from .preprocessing import directed


def potential(z, pairs):
    u,v = pairs
    diff = z[u]-z[v]
    return -.5*(diff.T@diff)


def pack(graphs):
    owners, pairs = [], []
    for i,(x,edges) in enumerate(graphs):
        offset = len(owners)
        pairs.extend((u+offset,v+offset) for u,v in edges)
        owners.extend([i]*len(x))
    x = torch.cat([x for x,_ in graphs])
    return x, directed(pairs,x.device), torch.tensor(owners,device=x.device), len(graphs)


def total(x, ids, n):
    return x.new_zeros(n,*x.shape[1:]).index_add_(0,ids,x)


class GIN(nn.Module):
    def __init__(self, inputs, d=4, use_base_branch=True, plain=False):
        super().__init__()
        self.layers = nn.ModuleList(nn.Sequential(nn.Linear(w,128),nn.ReLU(),
                  nn.Linear(128,128),nn.ReLU(),nn.BatchNorm1d(128)) for w in (inputs,128,128))
        self.proj_head = nn.Sequential(nn.Linear(128,128),nn.BatchNorm1d(128),
                                       nn.ReLU(),nn.Linear(128,128))
        self.f_exo = nn.Sequential(nn.Linear(inputs,128),nn.ReLU(),nn.Linear(128,d))
        self.channels = nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Linear(128,4))
        self.base = nn.Linear(128,2) if use_base_branch else None
        self.W = nn.Parameter(torch.empty(2,4))
        nn.init.xavier_uniform_(self.W)
        self.plain = plain

    def forward(self, batch, metric=None):
        x,index,group,n = batch
        src,dst = index
        h = x
        for layer in self.layers:
            h = layer(h+total(h[src],dst,len(h)))
        pooled = F.normalize(self.proj_head(total(h,group,n)),dim=1)
        base = self.base(pooled) if self.base else h.new_zeros((n,2))
        z = self.f_exo(x)
        u,v = index[:,:index.size(1)//2]
        w = self.channels(torch.cat((h[u]+h[v],(h[u]-h[v]).abs()),1)).softmax(1)
        diff = z[u]-z[v]
        outer = diff[:,:,None]*diff[:,None,:]
        Q = total(w[:,:,None,None]*outer[:,None],group[u],n)
        Q = Q/(total(w,group[u],n)[:,:,None,None]+1e-6)
        R = (self.W@Q.flatten(2)).reshape(n,2,z.size(1),z.size(1))
        if self.plain:
            R = torch.zeros_like(R)
        response = (R.diagonal(dim1=-2,dim2=-1).sum(-1) if metric is None
                    else (R*metric[:,None]).sum((-1,-2)))
        return base+response,R,z


@torch.no_grad()
def pooled_ttbn(model,batch):
    def calibrate(module,args):
        var,mean = torch.var_mean(args[0].double(),dim=0,correction=0)
        module.running_mean.copy_(mean)
        module.running_var.copy_(var)
    model.eval()
    hooks = [m.register_forward_pre_hook(calibrate) for m in model.modules()
             if isinstance(m,nn.BatchNorm1d)]
    try:
        return model(batch)
    finally:
        for hook in hooks:
            hook.remove()
