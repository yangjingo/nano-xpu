from types import SimpleNamespace
import numpy as np
import pytest
from nanoxpu.layers.dense_ops import TorchDense, TorchCollective, bind_dense
from nanoxpu.atom_catalog import cuda_execution_plan


def test_dense_and_embedding_reference():
    f = SimpleNamespace(linear=lambda x, w, b: x @ w.T + (0 if b is None else b),
                        embedding=lambda x, w: w[x])
    ops = TorchDense(f)
    w = np.array([[1, 2], [3, 4]])
    assert ops.linear(np.array([[2, 3]]), w, np.array([1, 2])).tolist() == [[9, 20]]
    assert ops.embedding(np.array([1]), w).tolist() == [[3, 4]]


def test_collective_binding_preserves_shard_identity():
    calls = []
    dist = SimpleNamespace(get_rank=lambda: 0, get_world_size=lambda: 2,
                           all_reduce=lambda x: calls.append(("reduce", x)),
                           gather=lambda x, out, dst: calls.append(("gather", x, out, dst)))
    c = TorchCollective(dist)
    layers = [SimpleNamespace(tp_rank=0, tp_size=2, dense_ops=None, collective=None)]
    model = SimpleNamespace(modules=lambda: layers)
    ops = object()
    bind_dense(model, ops, c)
    assert layers[0].dense_ops is ops and layers[0].collective is c
    c.all_reduce("y")
    c.gather("x", ["out"], 0)
    assert calls == [("reduce", "y"), ("gather", "x", ["out"], 0)]
    layers.append(SimpleNamespace(tp_rank=1, tp_size=2, dense_ops=None))
    with pytest.raises(ValueError, match="topology"):
        bind_dense(model, object(), c)
    assert layers[0].dense_ops is ops


def test_dense_and_collective_are_explicit_providers():
    ids = {a.id for a in cuda_execution_plan().atoms}
    assert {"dense_ops", "collective"} <= ids
