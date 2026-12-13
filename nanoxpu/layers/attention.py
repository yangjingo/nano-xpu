import torch
from torch import nn

from nanoxpu.utils.context import get_context
from nanoxpu.layers.attention_ops import GQAOps, execute_gqa


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        ops: GQAOps | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        if ops is None:
            from nanoxpu.vendor.cuda.attention import CUDAAttentionOps
            ops = CUDAAttentionOps()
        self.ops = ops

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        return execute_gqa(self.ops, q, k, v, self.k_cache, self.v_cache, get_context(), self.scale)
