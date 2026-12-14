from dataclasses import replace
from types import SimpleNamespace

import pytest

from nanoxpu.atom_catalog import CUDA_GQA, cuda_execution_plan
from nanoxpu.atoms import change_plan, resolve
from nanoxpu.engine.cuda_graph import CUDAGraphRunner, graph_buckets


@pytest.mark.parametrize("size,expected", [(1, [1]), (3, [1, 2, 3]), (8, [1, 2, 4, 8]),
                                            (17, [1, 2, 4, 8, 16, 17])])
def test_graph_buckets_cover_exact_capacity(size, expected):
    assert graph_buckets(size) == expected
    assert all(any(bucket >= n for bucket in expected) for n in range(1, size + 1))


def test_graph_is_optional_and_invalidated_by_operator_change():
    eager, captured = cuda_execution_plan(True), cuda_execution_plan(False)
    assert all(a.kind != "artifact" for a in eager.atoms)
    assert [a.id for a in captured.atoms][-2:] == ["cuda_graph", "step"]
    candidate = resolve(tuple(replace(a, impl="candidate.gqa") if a.id == CUDA_GQA.id else a
                              for a in captured.atoms), captured.capabilities)
    impact = change_plan(captured, candidate)
    assert impact["invalidate_artifacts"] == ["cuda_graph"]
    assert impact["capture_changes"]["cuda_graph"] == {
        "by_address": ["kv.physical@1"], "by_value": ["model.exec@1"]}
    assert impact["retained_state"] == []


def test_graph_close_fences_before_releasing_artifact():
    events = []
    def fail():
        events.append("fence")
        raise RuntimeError("not safe")
    torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=fail))
    graph = CUDAGraphRunner(torch, object(), SimpleNamespace(max_num_seqs=3))
    graph.vars = {"buffer": object()}
    graph.graphs = {1: object()}
    graph.pool = object()
    with pytest.raises(RuntimeError, match="not safe"):
        graph.close()
    assert graph.vars is not None and graph.graphs and graph.pool is not None
    torch.cuda.synchronize = lambda: events.append("safe")
    graph.close()
    assert events == ["fence", "safe"]
    assert graph.vars is None and not graph.graphs and graph.pool is None


def test_capture_rejects_changed_storage_before_any_replay():
    from nanoxpu.atoms import Bindings, Bound
    plan = cuda_execution_plan(False)
    address = [1, 1234]
    resources = {a.id: (lambda _: Bound(object())) for a in plan.atoms}
    resources["model_exec"] = lambda _: Bound(SimpleNamespace(capture_value=lambda: ("model", "ops")))
    resources["physical_kv"] = lambda _: Bound(SimpleNamespace(storage_token=lambda: tuple(address)))
    runtime = Bindings(plan, resources).start()
    guard = runtime.capture_guard("cuda_graph")
    guard()
    address[0] += 1  # Even reallocating at the same numerical address is stale.
    graph = CUDAGraphRunner(object(), object(), SimpleNamespace(max_num_seqs=1),
                            device=object(), check_capture=guard)
    with pytest.raises(RuntimeError, match="stale artifact"):
        graph.replay(None, None, None)
    runtime.close()


def test_by_value_capture_rejects_changed_operator_fingerprint():
    from nanoxpu.atoms import Bindings, Bound
    plan = cuda_execution_plan(False)
    value = ["model", "old-ops"]
    resources = {a.id: (lambda _: Bound(object())) for a in plan.atoms}
    resources["model_exec"] = lambda _: Bound(SimpleNamespace(capture_value=lambda: tuple(value)))
    resources["physical_kv"] = lambda _: Bound(SimpleNamespace(storage_token=lambda: (1, 4096)))
    runtime = Bindings(plan, resources).start()
    guard = runtime.capture_guard("cuda_graph")
    guard()
    value[1] = "new-ops"
    with pytest.raises(RuntimeError, match="stale artifact"):
        guard()
    runtime.close()


def test_capture_requires_explicit_value_and_address_contracts():
    from nanoxpu.atoms import Bindings, Bound
    plan = cuda_execution_plan(False)
    resources = {a.id: (lambda _: Bound(object())) for a in plan.atoms}
    resources["physical_kv"] = lambda _: Bound(SimpleNamespace(storage_token=lambda: (1, 4096)))
    runtime = Bindings(plan, resources).start()
    with pytest.raises(TypeError, match="capture_value"):
        runtime.capture_guard("cuda_graph")
    runtime.close()


def test_old_capture_never_touches_disposed_provider_even_with_identical_value():
    from nanoxpu.atoms import Atom, Bindings, Bound
    op = Atom("operation", "logic", "first", ("op@1",))
    graph = Atom("graph", "artifact", "graph", ("graph@1",), ("op@1",),
                 owner="worker", by_value=("op@1",))
    old = SimpleNamespace(capture_value=lambda: 1)
    def close():
        old.capture_value = lambda: pytest.fail("read disposed provider")
    b = Bindings(resolve((op, graph)), {"operation": lambda _: Bound(old, close),
                                        "graph": lambda _: Bound(object())}).start()
    guard = b.capture_guard("graph")
    b.apply(resolve((replace(op, impl="second"), graph)), base_identity=b.plan.identity,
            replacements={"operation": lambda _: Bound(SimpleNamespace(capture_value=lambda: 1))},
            quiesce=lambda: True, verify=lambda _: True)
    with pytest.raises(RuntimeError, match="stale artifact"):
        guard()
    b.capture_guard("graph")()
    b.close()
