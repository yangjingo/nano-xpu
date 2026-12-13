"""Architecture topology owns role relations, not device execution."""
from typing import Protocol


class Topology(Protocol):
    mode: str
    def router_args(self, workers): ...
    def expected_workers(self, workers): ...
    def shutdown_order(self, role): ...


class ColocatedTopology:
    mode = "colocated"

    def router_args(self, workers):
        return ["--worker-urls", *[worker.url for worker in workers]]

    def expected_workers(self, workers):
        return {(worker.url, "regular") for worker in workers}

    def shutdown_order(self, role):
        return {"router": 0, "colocated": 1}[role]


class PDTopology:
    mode = "disaggregated"

    def router_args(self, workers):
        args = ["--vllm-pd-disaggregation", "--kv-connector", "nixl"]
        for worker in workers:
            args += ["--" + worker.role, worker.url]
        return args

    def expected_workers(self, workers):
        return {(worker.url, worker.role) for worker in workers}

    def shutdown_order(self, role):
        return {"router": 0, "decode": 1, "prefill": 2}[role]


def topology_for(mode):
    if mode == "colocated":
        return ColocatedTopology()
    if mode == "disaggregated":
        return PDTopology()
    raise ValueError("unsupported architecture topology")
