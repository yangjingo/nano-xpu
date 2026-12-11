import torch
from torch import nn
from nanoxpu.vendor.torch_ops import TorchPointwise


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.pointwise_ops = TorchPointwise()

    def rms_forward(self, x):
        return self.pointwise_ops.rms(x, self.weight, self.eps)

    def add_rms_forward(self, x, residual):
        return self.pointwise_ops.add_rms(x, residual, self.weight, self.eps)

    def forward(self, x, residual=None):
        if residual is None:
            return self.rms_forward(x)
        return self.add_rms_forward(x, residual)
