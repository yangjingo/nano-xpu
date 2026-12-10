"""Original Torch pointwise semantics, with separately compiled functions."""
import torch
import torch.nn.functional as F


def silu_mul(x):
    x, y = x.chunk(2, -1)
    return F.silu(x) * y


def rms(x, weight, eps):
    orig_dtype = x.dtype
    x = x.float()
    var = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return x.to(orig_dtype) * weight


def add_rms(x, residual, weight, eps):
    orig_dtype = x.dtype
    x = x.float() + residual.float()
    # FP32 .to() can alias x; preserve the pre-normalization residual.
    residual = x.to(orig_dtype, copy=True)
    var = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return x.to(orig_dtype) * weight, residual


def apply_rotary_emb(x, cos, sin):
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


def rope(positions, query, key, cache):
    cos, sin = cache[positions].chunk(2, dim=-1)
    return apply_rotary_emb(query, cos, sin), apply_rotary_emb(key, cos, sin)


class EagerTorchPointwise:
    silu_mul = staticmethod(silu_mul)
    rms = staticmethod(rms)
    add_rms = staticmethod(add_rms)
    rope = staticmethod(rope)


class TorchPointwise:
    silu_mul = staticmethod(torch.compile(silu_mul))
    rms = staticmethod(torch.compile(rms))
    add_rms = staticmethod(torch.compile(add_rms))
    rope = staticmethod(torch.compile(rope))
