"""Check requested worker capabilities without loading model weights."""
from importlib import import_module
from types import SimpleNamespace

from nanoxpu.atom_catalog import worker_execution_plan


def probe(device, tp, graph):
    report = {"device": device, "tp": tp, "graph": graph, "ready": False, "devices": []}
    try:
        if not 1 <= tp <= 8 or (device == "cpu" and (tp != 1 or graph)):
            raise ValueError("CPU requires TP1 eager; CUDA supports TP1 through TP8")
        torch = import_module("torch")
        for dependency in ("transformers", "safetensors", "xxhash"):
            import_module(dependency)
        if device == "cuda":
            if not torch.cuda.is_available() or torch.cuda.device_count() < tp:
                raise RuntimeError("insufficient visible CUDA devices")
            if not torch.distributed.is_nccl_available():
                raise RuntimeError("CUDA worker requires NCCL")
            import_module("nanoxpu.vendor.cuda.attention")
        plan = worker_execution_plan(SimpleNamespace(device=device, tensor_parallel_size=tp, enforce_eager=not graph))
        for rank in range(tp):
            target = f"cuda:{rank}" if device == "cuda" else "cpu"
            value = torch.ones(2, device=target)
            if (value @ value).item() != 2:
                raise RuntimeError(f"device arithmetic failed on {target}")
            report["devices"].append(torch.cuda.get_device_name(rank) if device == "cuda" else "cpu")
        report.update(ready=True, plan_identity=plan.identity, torch=str(torch.__version__))
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        report["error"] = str(exc)
    return report
