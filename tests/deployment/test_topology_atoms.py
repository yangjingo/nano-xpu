from types import SimpleNamespace
import pytest
from nanoxpu.deployment.composition import bind_topology


@pytest.mark.parametrize("mode,roles,types", [
    ("colocated", ["colocated"], ["regular"]),
    ("disaggregated", ["prefill", "decode"], ["prefill", "decode"]),
])
def test_architecture_atoms_supply_router_and_role_order(mode, roles, types):
    runtime = bind_topology(mode)
    try:
        topology = runtime.get("architecture.topology@1")
        router = runtime.get("router.adapter@1")
        workers = [SimpleNamespace(role=role, url=f"http://worker{i}") for i, role in enumerate(roles)]
        observed = [{"url": worker.url, "worker_type": kind, "is_healthy": True}
                    for worker, kind in zip(workers, types)]
        assert router.pool_ready(workers, observed)
        assert not router.pool_ready(workers, observed + observed[:1])
        observed[0]["is_healthy"] = False
        assert not router.pool_ready(workers, observed)
        assert topology.shutdown_order("router") == 0
        if mode == "disaggregated":
            assert topology.shutdown_order("decode") < topology.shutdown_order("prefill")
            assert topology.router_args(workers)[:3] == ["--vllm-pd-disaggregation", "--kv-connector", "nixl"]
        else:
            assert topology.router_args(workers) == ["--worker-urls", workers[0].url]
    finally:
        runtime.close()
