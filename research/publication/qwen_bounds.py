"""Taylor-model propagation for independent updates to Qwen blocks 26 and 27.

Coefficients share the first adapter scale. Errors are absolute, elementwise,
and include floating-point padding. The operator and rounding assumptions
behind the numerical producer are described in MULTILAYER.md.
"""
import math
import torch

PAD = 2.0 ** -40
TINY = 1e-250


class Tube:
    def __init__(self, coeff, error):
        self.c = coeff
        self.e = error

    @classmethod
    def constant(cls, x, degree):
        zero = torch.zeros_like(x)
        return cls([x] + [zero] * degree, zero)

    def size(self):
        return sum((x.abs() for x in self.c), self.e)

    def radius(self):
        return sum((x.abs() for x in self.c[1:]), self.e) * (1+PAD) + TINY

    def map(self, fn):
        """Rearrange coordinates, with identical indexing on each term."""
        return Tube([fn(x) for x in self.c], fn(self.e))

    def __add__(self, other):
        if isinstance(other, Tube):
            coeff = [x+y for x,y in zip(self.c,other.c,strict=True)]
            magnitude = self.size() + other.size()
            return Tube(coeff, self.e + other.e + PAD*magnitude + TINY)
        return Tube([self.c[0]+other,*self.c[1:]], self.e+PAD*(self.c[0].abs()+abs(other)+self.e)+TINY)

    def __mul__(self, other):
        if not isinstance(other, Tube):
            return Tube([x*other for x in self.c], (self.e+PAD*self.size())*abs(other)+TINY)
        a,b = self.size(),other.size()
        error = a*other.e + b*self.e + PAD*(a*b) + TINY
        coeff = []
        for i,x in enumerate(self.c):
            coeff.append(sum(self.c[k]*other.c[i-k] for k in range(i+1)))
            for j in range(len(self.c)-i,len(self.c)):
                error = error + (x*other.c[j]).abs()
        return Tube(coeff,error)

    def total(self, dim):
        pad = max(PAD,self.e.shape[dim]*2.0**-50)
        error = (self.e+pad*self.size()).sum(dim,keepdim=True)*(1+pad)+TINY
        return Tube([x.sum(dim,keepdim=True) for x in self.c],error)

    def linear(self, w):
        """Inflate by a dot-product error allowance on every coefficient."""
        pad = max(PAD, w.shape[1]*2.0**-50)
        err = ((self.e+pad*self.size()) @ w.abs().T)*(1+pad)+TINY
        return Tube([x @ w.T for x in self.c], err)

    def series(self, coeff, remainder):
        z = Tube([torch.zeros_like(self.c[0]),*self.c[1:]], self.e)
        value = z * coeff[-1] + coeff[-2]
        for v in reversed(coeff[:-2]):
            value = value*z + v
        r = self.radius()
        magnitude = sum(v.abs()*r.pow(i) for i,v in enumerate(coeff))
        return Tube(value.c, value.e+remainder*(1+PAD)+PAD*magnitude+TINY)

    def inverse(self, p):
        x,r = self.c[0], self.radius()
        lower = x-r-PAD*(x.abs()+r)
        # A crossed denominator makes this interval inconclusive. The driver can bisect it.
        valid = (lower>0) & torch.isfinite(lower)
        safe = torch.where(valid,lower,torch.ones_like(lower))
        center = torch.where(valid,x,torch.ones_like(x))
        coeff = [center.pow(p)]
        factor = 1.
        for k in range(1,len(self.c)):
            factor *= (p-k+1)/k
            coeff.append(center.pow(p-k)*factor)
        k = len(self.c)
        rem = abs(factor*(p-k+1)/k)*safe.pow(p-k)*r.pow(k)
        return self.series(coeff,torch.where(valid,rem,torch.full_like(rem,float("inf"))))

    def exp(self):
        x,r = self.c[0],self.radius()
        k = len(self.c)
        base = x.exp()
        coeff = [base/math.factorial(i) for i in range(k)]
        upper = (x+r+PAD*(x.abs()+r)).exp()
        return self.series(coeff, upper*r.pow(k)/math.factorial(k))

    def rms(self, norm):
        n = self.c[0].shape[-1]
        assert n & (n-1) == 0
        denom = (self*self).total(-1)*(1/n) + norm.variance_epsilon
        return self * denom.inverse(-.5) * norm.weight.double()

    def silu(self):
        sign = torch.where(self.c[0] >= 0, 1., -1.).double()
        part = ((self*(-sign)).exp()+1).inverse(-1.)
        return self * (part*sign + (1-sign)/2)


def rotate(x,cos,sin):
    def half(v, signed):
        a,b = v.chunk(2,dim=-1)
        return torch.cat((-b if signed else b,a),dim=-1)
    turn = Tube([half(v,True) for v in x.c],half(x.e,False))
    return x*cos + turn*sin


def final_block(layer,x,rope):
    """All keys and values, final query. No padding, same fixed position indices."""
    attn = layer.self_attn
    dim = attn.head_dim
    assert attn.q_proj.bias is None and attn.sliding_window is None
    cos,sin = [z.double()[:,None,:,:] for z in rope]
    state = x.rms(layer.input_layernorm)
    last = state.map(lambda v:v[:,-1:])
    def heads(t,projection):
        return t.linear(projection.weight.double()).map(
            lambda v:v.reshape(v.shape[0],v.shape[1],-1,dim).transpose(1,2))
    q = rotate(heads(last,attn.q_proj).rms(attn.q_norm),cos[:,:,-1:],sin[:,:,-1:])
    key = rotate(heads(state,attn.k_proj).rms(attn.k_norm),cos,sin)
    value = heads(state,attn.v_proj)
    def repeat(v):
        return v.repeat_interleave(attn.num_key_value_groups,dim=1)
    scores = (q * key.map(repeat)).total(-1)*attn.scaling
    weights = (scores + (-scores.c[0].amax(2,keepdim=True))).exp()
    mixture = (weights*value.map(repeat)).total(2) * weights.total(2).inverse(-1.)
    attention = mixture.map(lambda v:v.flatten(1)).linear(attn.o_proj.weight.double())
    residual = x.map(lambda v:v[:,-1]) + attention
    y = residual.rms(layer.post_attention_layernorm)
    h = y.linear(layer.mlp.gate_proj.weight.double()).silu() * y.linear(layer.mlp.up_proj.weight.double())
    return residual + h.linear(layer.mlp.down_proj.weight.double()), h


def reference_rows(u, group, near=32, fixed=None):
    """Keep the closest normalized rivals and a common lower bound for the tail."""
    y = group["y"].double()
    u2 = u.square().sum(1)
    masks = {}
    for offset,chunk in enumerate(y.split(32)):
        scores = chunk @ u.T
        winner = scores.argmax(1) if fixed is None else fixed[offset*32:offset*32+len(chunk)]
        gap = scores.gather(1,winner[:,None]) - scores
        products = u2[winner,None] + u2[None,:]
        # Cross term and squared norms are padded before the square root.
        upper = (products - 2*(u[winner] @ u.T) + 1e-10*products + TINY).sqrt()*(1+PAD)
        slack = 1e-10*products.sqrt()*chunk.norm(dim=1,keepdim=True) + TINY
        clearance = (gap-slack)/upper
        clearance.scatter_(1,winner[:,None],float("inf"))
        dist,rivals = clearance.topk(near+1,dim=1,largest=False)
        subset = rivals[:,:near]
        directions = (u[winner,None,:]-u[subset])/upper.gather(1,subset)[:,:,None]
        values = dict(winner=winner, margins=dist[:,:near], tail=dist[:,-1], directions=directions,
                      gap=scores.topk(2,dim=1).values.diff(dim=1).abs().flatten())
        for k,v in values.items():
            masks.setdefault(k,[]).append(v)
    return {k:torch.cat(v) for k,v in masks.items()}


def clearance(delta, refs, idx):
    # For each near rival use the signed coefficients. For every other rival use Cauchy.
    if "recenter" in refs:
        base = refs["recenter"][idx].double()
        center = base + delta.c[0]
        fresh = reference_rows(refs["u"],{"y":center},fixed=refs["winner"][idx])
        error = delta.e + PAD*(base.abs()+delta.c[0].abs()) + TINY
        residual = Tube([torch.zeros_like(center), *delta.c[1:]],error)
        return clearance(residual,fresh,torch.arange(len(idx),device=idx.device))
    v = refs["directions"][idx]
    magnitudes = sum(x.norm(dim=1) for x in delta.c)
    remaining = delta.e.norm(dim=1)*(1+1e-10) + magnitudes*1e-10 + TINY
    projections = [(v*x[:,None,:]).sum(2) for x in delta.c]
    near = refs["margins"][idx]+projections[0]-sum(x.abs() for x in projections[1:])
    floor = torch.minimum(near.amin(1),refs["tail"][idx]-magnitudes)
    return floor-remaining, refs["margins"][idx,0]-magnitudes-remaining


def effects(layer, group, refs, idx, factors, budget, left, right, degree):
    (a,b),(c,d) = [(x.double(),y.double()) for x,y in factors]
    base = group["x"][idx].double()
    h0 = group["h"][idx].double()
    change = Tube.constant(h0,degree).linear(a).linear(b)
    zeros = torch.zeros_like(base)
    midpoint = (left+right)/2
    half = (right-left)/2
    delta = Tube([change.c[0]*midpoint,change.c[0]*half]+[zeros]*(degree-1),
                 change.e + PAD*change.size())
    y,h = final_block(layer,delta+base,group["rope"])
    original = group["y"][idx].double()
    moved = y + (-original)
    fixed = moved + h.linear(c).linear(d)
    low,scalar = clearance(moved,refs,idx)
    high,scalar_high = clearance(fixed,refs,idx)
    # Whiten the two rows. A computed inverse is only a choice of coordinates.
    # Gershgorin and an explicit product allowance bound the true minimum singular value.
    transform = torch.linalg.inv(torch.linalg.cholesky(c @ c.T))
    white = transform @ c
    err = (transform.abs() @ c.abs()).norm()*1e-10
    defect = (white @ white.T-torch.eye(2,dtype=c.dtype,device=c.device)).abs().sum(1).max()
    minimum = (1-defect-1e-9*(1+white.square().sum())).sqrt()-err
    projected = h.linear(c).linear(transform)
    radius = (sum(x.norm(dim=1) for x in projected.c)+projected.e.norm(dim=1))*budget*(1+1e-9)/minimum
    segment = torch.minimum(low,high)
    row_bound = torch.minimum(segment,low-radius)
    return torch.stack((segment, row_bound, torch.minimum(scalar,scalar_high)),1)
