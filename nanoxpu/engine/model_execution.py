"""Bind model logic separately from parameter ownership.

A cold candidate may rebind a compatible model structure, but this module
does not authorize online mutation or retention of previously computed KV.
"""
from nanoxpu.atoms import EffectScope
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
        self.effects = EffectScope()

    def start(self):
        if self.ready or self.effects.closed:
            raise RuntimeError("model execution already bound or disposed")
        bind_dense(self.model, self.dense, self.collective, assign=self.effects.assign)
        bind_pointwise(self.model, self.pointwise, assign=self.effects.assign)
        for layer in self.model.model.layers:
            self.effects.assign(layer.self_attn.attn, "ops", self.attention)
            self.effects.assign(layer, "ffn_executor", self.ffn)
        self.ready = True

    def capture_value(self):
        if not self.ready:
            raise RuntimeError("model execution is not bound")
        return (id(self.model), id(self.attention), id(self.ffn), id(self.dense),
                id(self.collective), id(self.pointwise))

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
        self.effects.close()
