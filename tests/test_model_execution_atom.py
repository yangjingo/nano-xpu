from types import SimpleNamespace
import pytest
from nanoxpu.engine.model_execution import ModelExecution


def test_rebind_logic_without_reallocating_model_parameters():
    weight, cache = object(), object()
    attn = SimpleNamespace(ops=None, k_cache=cache, v_cache=cache)
    layer = SimpleNamespace(self_attn=SimpleNamespace(attn=attn), ffn_executor=None)
    dense_layer = SimpleNamespace(dense_ops=None, collective=None, tp_rank=0, tp_size=1, weight=weight)
    norm = SimpleNamespace(pointwise_ops=None, weight=weight)

    class Model:
        model = SimpleNamespace(layers=[layer])
        def modules(self):
            return [attn, dense_layer, norm]
        def __call__(self, ids, positions):
            return ids, positions
        def compute_logits(self, hidden):
            return hidden

    model = Model()
    collective = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    events = []
    first = ModelExecution(model, object(), object(), object(), collective, object(), lambda: events.append("fence"))
    first.start()
    assert first.forward(1, 2) == (1, 2)
    assert attn.ops is first.attention and layer.ffn_executor is first.ffn
    first.close()
    assert attn.ops is layer.ffn_executor is dense_layer.dense_ops is dense_layer.collective is norm.pointwise_ops is None
    with pytest.raises(RuntimeError):
        first.forward(1, 2)
    second = ModelExecution(model, object(), object(), object(), collective, object(), lambda: None)
    second.start()
    assert attn.ops is second.attention and layer.ffn_executor is second.ffn
    assert dense_layer.weight is norm.weight is weight and attn.k_cache is cache
    assert events == ["fence"]


def test_failed_partial_binding_restores_all_operator_slots_after_fence():
    class BrokenLayer:
        def __init__(self):
            self.self_attn = SimpleNamespace(attn=SimpleNamespace(ops="previous"))
            self._ffn = "previous"
        @property
        def ffn_executor(self):
            return self._ffn
        @ffn_executor.setter
        def ffn_executor(self, value):
            raise RuntimeError("injected setter failure")

    layer = BrokenLayer()
    dense = SimpleNamespace(dense_ops="old dense", collective="old collective", tp_rank=0, tp_size=1)
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]), modules=lambda: [dense])
    collective = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    events = []
    execution = ModelExecution(model, object(), object(), object(), collective, object(), lambda: events.append("fence"))
    with pytest.raises(RuntimeError, match="setter failure"):
        execution.start()
    execution.close()
    assert events == ["fence"]
    assert layer.self_attn.attn.ops == layer.ffn_executor == "previous"
    assert dense.dense_ops == "old dense" and dense.collective == "old collective"
