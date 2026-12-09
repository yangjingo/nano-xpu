"""Bind model logic separately from parameter ownership.

A cold candidate may rebind a compatible model structure, but this module
does not authorize online mutation or retention of previously computed KV.
"""
from nanoxpu.layers.dense_ops import bind_dense
from nanoxpu.layers.pointwise_ops import bind_pointwise


class UnboundOperator:
    def __getattr__(self, name):
        raise RuntimeError(f"operator {name} is not bound")


class ModelExecution:
    def __init__(self, model, attention, ffn, dense, collective, pointwise, synchronize):
        self.model = model
        self.attention, self.ffn = attention, ffn
        self.dense, self.collective, self.pointwise = dense, collective, pointwise
        self.synchronize = synchronize
        self.ready = False

    def start(self):
        if self.ready:
            raise RuntimeError("model execution already bound")
        bind_dense(self.model, self.dense, self.collective)
        bind_pointwise(self.model, self.pointwise)
        for layer in self.model.model.layers:
            layer.self_attn.attn.ops = self.attention
            layer.ffn_executor = self.ffn
        self.ready = True

    def forward(self, ids, positions):
        if not self.ready:
            raise RuntimeError("model execution not bound")
        return self.model(ids, positions)

    def logits(self, hidden):
        if not self.ready:
            raise RuntimeError("model execution not bound")
        return self.model.compute_logits(hidden)

    def close(self):
        self.ready = False
        self.synchronize()
        unbound = UnboundOperator()
        for layer in self.model.model.layers:
            layer.self_attn.attn.ops = unbound
            layer.ffn_executor = unbound
        for module in self.model.modules():
            if hasattr(module, "dense_ops"):
                module.dense_ops = unbound
            if hasattr(module, "pointwise_ops"):
                module.pointwise_ops = unbound
