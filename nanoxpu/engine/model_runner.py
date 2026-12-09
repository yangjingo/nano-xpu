import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from nanoxpu.platform import CUDAPlatform, CUDADeviceOps
from nanoxpu.atoms import Bound, change_plan
from nanoxpu.atom_registry import bind_registered, select_factories
from nanoxpu.atom_catalog import CUDA_PLATFORM, CUDA_DEVICE, CUDA_GQA, LOCAL_FFN, DENSE_OPS, COLLECTIVE, POINTWISE, MODEL_WEIGHTS, MODEL_EXEC, SAMPLER, PHYSICAL_KV, CUDA_GRAPH, BATCH, WARMUP, STEP, TP_CHANNEL, cuda_execution_plan
from nanoxpu.layers.ffn_executor import LocalFFNExecutor
from nanoxpu.layers.dense_ops import TorchDense, TorchCollective
import torch.nn.functional as F
from nanoxpu.vendor.torch_ops import TorchPointwise
from nanoxpu.engine.weights import ModelWeights
from nanoxpu.engine.model_execution import ModelExecution, UnboundOperator
from nanoxpu.engine.step import bind_step_executor
from nanoxpu.engine.warmup import WorkerWarmup
from nanoxpu.engine.batch import BatchBuilder
from nanoxpu.engine.tp_channel import TPChannel
from nanoxpu.kv.storage import PagedKVPool
from nanoxpu.engine.cuda_graph import CUDAGraphRunner

from nanoxpu.config import Config
from nanoxpu.engine.sequence import Sequence
from nanoxpu.models.qwen3 import Qwen3ForCausalLM
from nanoxpu.layers.sampler import Sampler
from nanoxpu.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event], *, selected_plan=None, providers=()):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.step_executor = None
        self.channel = None
        self._change_capacity = None

        def bind_platform(_):
            platform = CUDAPlatform(torch, dist)
            return Bound(platform, platform.close, lambda: platform.start(config, rank))

        def bind_device(deps):
            return Bound(CUDADeviceOps(deps["platform.cuda.lifecycle@1"].torch))

        def bind_batch(deps):
            return Bound(BatchBuilder(torch, deps["platform.device@1"], config.kvcache_block_size))

        def bind_weights(deps):
            def create():
                torch.set_default_dtype(hf_config.dtype)
                torch.set_default_device("cuda")
                unbound = UnboundOperator()
                return Qwen3ForCausalLM(hf_config, unbound, unbound)
            weights = ModelWeights(create, load_model, config.model, deps["platform.device@1"].synchronize)
            return Bound(weights, weights.close, weights.start)

        def bind_model_exec(deps):
            executor = ModelExecution(deps["model.weights@1"].model, deps["attention.gqa@1"],
                                      deps["ffn.dense@1"], deps["linear.dense@1"],
                                      deps["collective.tp@1"], deps["operator.pointwise@1"],
                                      deps["platform.device@1"].synchronize)
            return Bound(executor, executor.close, executor.start)

        def bind_warmup(deps):
            return Bound(WorkerWarmup(config, rank, deps["platform.device@1"], deps["exec.batch@1"],
                                      deps["model.exec@1"], deps["sample.tokens@1"], torch.inference_mode))

        def bind_kv(deps):
            pool = PagedKVPool(torch, config, deps["model.weights@1"].model,
                               self.world_size, deps["platform.device@1"], fixed_blocks=self._change_capacity)

            def start():
                deps["exec.warmup@1"].run()
                pool.start()

            return Bound(pool, pool.close, start)

        def bind_graph(deps):
            graph = CUDAGraphRunner(torch, deps["model.exec@1"].model, config, deps["platform.device@1"])
            return Bound(graph, graph.close, graph.capture)

        def bind_step(deps):
            return Bound(bind_step_executor(rank, deps["exec.batch@1"], deps["model.exec@1"],
                                            deps["sample.tokens@1"], torch.inference_mode,
                                            deps.get("exec.graph@1")))

        def bind_channel(deps):
            channel = TPChannel(config, rank, event, deps["collective.tp@1"].barrier)
            return Bound(channel, channel.close, channel.start)

        def bind_attention(_):
            from nanoxpu.vendor.cuda.attention import CUDAAttentionOps
            return Bound(CUDAAttentionOps())

        default_dtype = torch.get_default_dtype()
        factories = {
            CUDA_PLATFORM.id: bind_platform,
            CUDA_DEVICE.id: bind_device,
            BATCH.id: bind_batch,
            CUDA_GQA.id: bind_attention,
            LOCAL_FFN.id: lambda _: Bound(LocalFFNExecutor()),
            DENSE_OPS.id: lambda _: Bound(TorchDense(F)),
            COLLECTIVE.id: lambda _: Bound(TorchCollective(dist)),
            POINTWISE.id: lambda _: Bound(TorchPointwise()),
            MODEL_WEIGHTS.id: bind_weights,
            MODEL_EXEC.id: bind_model_exec,
            SAMPLER.id: lambda _: Bound(Sampler()),
            WARMUP.id: bind_warmup,
            PHYSICAL_KV.id: bind_kv,
            STEP.id: bind_step,
        }
        if not self.enforce_eager:
            factories[CUDA_GRAPH.id] = bind_graph
        if self.world_size > 1:
            factories[TP_CHANNEL.id] = bind_channel
        self.default_plan = cuda_execution_plan(self.enforce_eager, self.world_size)
        self.default_factories = factories
        self.providers = tuple(providers)
        self.platform_atoms = bind_registered(self.default_plan, factories,
                                             selected=selected_plan, alternatives=providers)
        try:
            self.platform_atoms.start()
            self.platform = self.platform_atoms.get("platform.cuda.lifecycle@1")
            self.step_executor = self.platform_atoms.get("exec.step@1")
            if self.world_size > 1:
                self.channel = self.platform_atoms.get("worker.tp_channel@1")
        finally:
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)

        if self.world_size > 1 and rank > 0:
            self.loop()

    def apply_atoms(self, target, *, base_identity, verify, empty):
        """Single-rank empty apply of registered execution providers.

        Host owns admission and allocator emptiness. Device sync is performed
        here, and the physical KV pool, if rebuilt, must keep its old capacity.
        Native platform, weight structure and TP IPC changes require restart.
        """
        runtime = self.platform_atoms
        runtime._check_owner()
        if self.world_size != 1:
            raise RuntimeError("multi-rank apply requires coordinated transaction")
        if empty() is not True:
            raise RuntimeError("worker apply requires an empty engine")
        target, factories = select_factories(self.default_plan, self.default_factories,
                                            selected=target, alternatives=self.providers)
        impact = change_plan(runtime.plan, target)
        affected = set(impact["affected_atoms"])
        if affected & {"cuda_platform", "cuda_device", "collective", "model_weights", "tp_channel"}:
            raise ValueError("platform, topology or weight changes require restart")
        if "physical_kv" in impact["changed_atoms"]:
            raise ValueError("physical KV implementation changes require restart")
        replacements = {key: factories[key] for key in impact["changed_atoms"]}
        device = runtime.get("platform.device@1")
        self._change_capacity = self.config.num_kvcache_blocks
        old_dtype = torch.get_default_dtype()
        try:
            # Restore allocation context for KV/graph reconstruction; ordinary
            # steady-state execution uses explicit device upload.
            torch.set_default_device("cuda")
            torch.set_default_dtype(self.config.hf_config.dtype)

            def quiesce():
                if empty() is not True:
                    return False
                device.synchronize()
                return True

            def check(values):
                return self.config.num_kvcache_blocks == self._change_capacity and verify(values) is True

            return runtime.apply(target, base_identity=base_identity, replacements=replacements,
                                 quiesce=quiesce, verify=check,
                                 rebuild_empty_state=("physical_kv",))
        finally:
            torch.set_default_device("cpu")
            torch.set_default_dtype(old_dtype)
            self._change_capacity = None
            self.step_executor = runtime.get("exec.step@1") if runtime.ready else None

    def runtime_snapshot(self):
        result = self.platform_atoms.snapshot()
        result["rank"] = self.rank
        result["generation"] = self.config.engine_generation
        return result

    def exit(self):
        self.platform_atoms.close()
        self.step_executor = None
        self.channel = None

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        return self.channel.read()

    def write_shm(self, method_name, *args):
        self.channel.write(method_name, *args)

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        if not self.platform_atoms.ready or self.step_executor is None:
            raise RuntimeError("worker composition unavailable")
        return self.step_executor(seqs, is_prefill)
