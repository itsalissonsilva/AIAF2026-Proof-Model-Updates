"""Univariate Taylor models on [-1,1]. All reported enclosures are float64 estimates."""
import math
import torch


class SplitRequired(Exception):
    """The expansion would cross a pole or overflow."""


class Jet:
    """Coefficients through fixed degree, plus an elementwise absolute error."""

    def __init__(self, coeff, error):
        self.c = coeff
        self.e = error

    @classmethod
    def segment(cls, base, displacement, lo, hi, degree):
        center = base + displacement * ((lo + hi) / 2)
        slope = displacement * ((hi - lo) / 2)
        zero = torch.zeros_like(center)
        return cls([center, slope] + [zero] * (degree - 1), zero)

    def radius(self):
        return sum((v.abs() for v in self.c[1:]), self.e)

    def __add__(self, other):
        if isinstance(other, Jet):
            return Jet([x + y for x, y in zip(self.c, other.c, strict=True)], self.e + other.e)
        return Jet([self.c[0] + other, *self.c[1:]], self.e)

    def __mul__(self, other):
        if not isinstance(other, Jet):
            return Jet([v * other for v in self.c], self.e * abs(other))
        coeff = []
        tail = (sum(v.abs() for v in self.c) * other.e
                + sum(v.abs() for v in other.c) * self.e + self.e * other.e)
        for i, x in enumerate(self.c):
            coeff.append(sum(self.c[k] * other.c[i-k] for k in range(i+1)))
            for j in range(len(self.c)-i, len(self.c)):
                tail = tail + (x * other.c[j]).abs()
        return Jet(coeff, tail)

    def map(self, fn):
        """Indexing, reshaping, or linear maps with nonnegative entries."""
        return Jet([fn(v) for v in self.c], fn(self.e))

    def linear(self, weight):
        return Jet([v @ weight.T for v in self.c], self.e @ weight.abs().T)

    def sum(self, axis):
        return self.map(lambda v: v.sum(axis, keepdim=True))

    def series(self, coeff, remainder):
        deviation = Jet([torch.zeros_like(self.c[0]), *self.c[1:]], self.e)
        result = deviation * coeff[-1] + coeff[-2]
        for constant in reversed(coeff[:-2]):
            result = result * deviation + constant
        return Jet(result.c, result.e + remainder)

    def power(self, p):
        """Negative powers on a strictly positive interval."""
        center = self.c[0]
        radius = self.radius()
        lower = center - radius
        if not (lower > 0).all():
            raise SplitRequired()
        leading = [center.pow(p)]
        factor = 1.
        for k in range(1, len(self.c)):
            factor *= (p - k + 1) / k
            leading.append(center.pow(p-k) * factor)
        k = len(self.c)
        remainder = abs(factor * (p-k+1) / k) * lower.pow(p-k) * radius.pow(k)
        return self.series(leading, remainder)

    def exp(self):
        center = self.c[0]
        radius = self.radius()
        k = len(self.c)
        coeff = [center.exp() / math.factorial(i) for i in range(k)]
        error = (center + radius).exp() * radius.pow(k) / math.factorial(k)
        return self.series(coeff, error)

    def rms(self, module):
        width = self.c[0].shape[-1]
        scale = ((self * self).sum(-1) * (1 / width) + module.eps).power(-.5)
        return self * scale * (1 + module.weight.double())

    def gelu(self):
        t = (self + self * self * self * 0.044715) * math.sqrt(2 / math.pi)
        # sigmoid(2t) via exp(-2|center|), choosing the branch once per coordinate.
        sign = torch.where(t.c[0] >= 0, 1., -1.).double()
        fraction = ((t * (-2 * sign)).exp() + 1).power(-1.)
        return self * (fraction * sign + (1 - sign) / 2)


def through_block(x, layer, cos, sin):
    """Final query only, all keys and values. Input is a single unpadded causal prefix."""
    a = layer.self_attn
    width = a.head_dim
    head_count = a.q_proj.out_features // width
    assert a.k_proj.out_features == width and a.v_proj.out_features == width
    assert a.attn_logit_softcapping is None and not a.q_proj.bias
    assert x.c[0].shape[0] <= a.config.sliding_window

    def rotate(z, c, s):
        first = z.map(lambda v: v[..., :width//2])
        second = z.map(lambda v: v[..., width//2:])
        rotated = Jet([torch.cat((-y, x), -1) for x, y in zip(first.c, second.c, strict=True)],
                      torch.cat((second.e, first.e), -1))
        return z * c + rotated * s

    hidden = x.rms(layer.input_layernorm)
    last = hidden.map(lambda v: v[-1:])
    q = last.linear(a.q_proj.weight.double()).map(lambda v: v.reshape(head_count, 1, width))
    key = hidden.linear(a.k_proj.weight.double())
    value = hidden.linear(a.v_proj.weight.double())
    q = rotate(q.rms(a.q_norm), cos[-1:], sin[-1:])
    key = rotate(key.rms(a.k_norm), cos, sin)
    scores = (q * key).sum(-1) * a.scaling
    weights = (scores + (-scores.c[0].amax(dim=1, keepdim=True))).exp()
    weighted = (weights * value).sum(1) * weights.sum(1).power(-1.)
    mixed = weighted.map(lambda v: v.reshape(1, -1)).linear(a.o_proj.weight.double())
    after = x.map(lambda v: v[-1:]) + mixed.rms(layer.post_attention_layernorm)
    mlp = after.rms(layer.pre_feedforward_layernorm)
    gate = mlp.linear(layer.mlp.gate_proj.weight.double()).gelu()
    up = mlp.linear(layer.mlp.up_proj.weight.double())
    out = (gate * up).linear(layer.mlp.down_proj.weight.double())
    return after + out.rms(layer.post_feedforward_layernorm)
