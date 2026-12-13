"""Optional real PyTorch CPU numerical checks, runnable outside minimal CPU CI."""
import torch
import torch.nn.functional as F
from nanoxpu.vendor.torch_ops import TorchPointwise


def main():
    torch.manual_seed(23)
    p = TorchPointwise()
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(3, 8, dtype=dtype)
        a, b = x.chunk(2, -1)
        torch.testing.assert_close(p.silu_mul(x.clone()), F.silu(a) * b)
        w = torch.randn(8, dtype=dtype)
        y = x.float()
        expected = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(dtype) * w
        torch.testing.assert_close(p.rms(x.clone(), w, 1e-6), expected)
        r = torch.randn_like(x)
        y = x.float() + r.float()
        expected = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).to(dtype) * w
        out, residual = p.add_rms(x.clone(), r.clone(), w, 1e-6)
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(residual, y.to(dtype))
        q, k = torch.randn(3, 2, 8, dtype=dtype), torch.randn(3, 1, 8, dtype=dtype)
        pos, freq = torch.tensor([0, 2, 3]), torch.randn(4, 1, 4)
        cache = torch.cat([freq.cos(), freq.sin()], -1)
        cos, sin = cache[pos].chunk(2, -1)
        def oracle(v):
            a, b = v.float().chunk(2, -1)
            return torch.cat((a*cos-b*sin, b*cos+a*sin), -1).to(dtype)
        oq, ok = p.rope(pos, q, k, cache)
        torch.testing.assert_close(oq, oracle(q))
        torch.testing.assert_close(ok, oracle(k))
        print(dtype, "4 operator checks passed")
    print("CPU numerical checks: 8 passed")


if __name__ == "__main__":
    main()
