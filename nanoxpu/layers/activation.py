import torch
from torch import nn
from nanoxpu.vendor.torch_ops import TorchPointwise


class SiluAndMul(nn.Module):
    def __init__(self):
        super().__init__()
        self.pointwise_ops = TorchPointwise()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_ops.silu_mul(x)
