from types import SimpleNamespace
from nanoxpu.layers.pointwise_ops import bind_pointwise
from nanoxpu.atom_catalog import cuda_execution_plan


def test_pointwise_binding_leaves_weight_and_rope_storage_unchanged():
    weight, cache, previous, selected = object(), object(), object(), object()
    norm = SimpleNamespace(pointwise_ops=previous, weight=weight)
    rope = SimpleNamespace(pointwise_ops=previous, cos_sin_cache=cache)
    other = SimpleNamespace(weight=weight)
    bind_pointwise(SimpleNamespace(modules=lambda: [norm, rope, other]), selected)
    assert norm.pointwise_ops is rope.pointwise_ops is selected
    assert norm.weight is weight and rope.cos_sin_cache is cache
    assert not hasattr(other, "pointwise_ops")
    assert any(a.id == "pointwise" for a in cuda_execution_plan().atoms)
