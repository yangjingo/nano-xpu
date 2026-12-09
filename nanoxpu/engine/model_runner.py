import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory
from nanoxpu.engine.identity import shared_memory_name
from nanoxpu.platform import CUDAPlatform, CUDADeviceOps
from nanoxpu.atoms import Bindings, Bound
from nanoxpu.atom_catalog import CUDA_PLATFORM, CUDA_DEVICE, CUDA_GQA, LOCAL_FFN, DENSE_OPS, COLLECTIVE, POINTWISE, MODEL_WEIGHTS, MODEL_EXEC, SAMPLER, PHYSICAL_KV, CUDA_GRAPH, BATCH, STEP, cuda_execution_plan
from nanoxpu.vendor.cuda.attention import CUDAAttentionOps
from nanoxpu.layers.ffn_executor import LocalFFNExecutor
from nanoxpu.layers.dense_ops import TorchDense, TorchCollective
import torch.nn.functional as F
from nanoxpu.vendor.torch_ops import TorchPointwise
from nanoxpu.engine.weights import ModelWeights
from nanoxpu.engine.model_execution import ModelExecution, UnboundOperator
from nanoxpu.engine.step import StepExecutor, execute_step
from nanoxpu.engine.batch import BatchBuilder
from nanoxpu.kv.storage import PagedKVPool
from nanoxpu.engine.cuda_graph import CUDAGraphRunner

from nanoxpu.config import Config
from nanoxpu.engine.sequence import Sequence
from nanoxpu.models.qwen3 import Qwen3ForCausalLM
from nanoxpu.layers.sampler import Sampler
from nanoxpu.utils.context import set_context, get_context, reset_context
from nanoxpu.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.graph_runner = None
        self.step_executor = None
        self.model_executor = None

        def bind_platform(_):
            platform = CUDAPlatform(torch, dist)
            return Bound(platform, platform.close, lambda: platform.start(config, rank))

        def bind_device(_):
            self.device = CUDADeviceOps(torch)
            return Bound(self.device)

        def bind_batch(deps):
            self.batch_builder = BatchBuilder(torch, deps["platform.device@1"], self.block_size)
            return Bound(self.batch_builder)

        def bind_weights(deps):
            def create():
                torch.set_default_dtype(hf_config.dtype)
                torch.set_default_device("cuda")
                unbound = UnboundOperator()
                return Qwen3ForCausalLM(hf_config, unbound, unbound)

            weights = ModelWeights(create, load_model, config.model, deps['platform.device@1'].synchronize)
            def close():
                weights.close()
                self.model = None
            return Bound(weights, close, weights.start)

        def bind_model_exec(deps):
            executor = ModelExecution(deps["model.weights@1"].model, deps["attention.gqa@1"],
                                      deps["ffn.dense@1"], deps["linear.dense@1"],
                                      deps["collective.tp@1"], deps["operator.pointwise@1"],
                                      deps['platform.device@1'].synchronize)
            self.model_executor = executor

            def close():
                executor.close()
                self.model_executor = None

            return Bound(executor, close, executor.start)

        def bind_kv(deps):
            self.model = deps["model.weights@1"].model
            self.sampler = deps["sample.tokens@1"]
            self.warmup_model()
            pool = PagedKVPool(torch, config, self.model, self.world_size, deps['platform.device@1'])

            def start():
                pool.start()
                self.kv_cache = pool.cache

            def close():
                pool.close()
                self.kv_cache = None

            return Bound(pool, close, start)

        def bind_graph(deps):
            graph = CUDAGraphRunner(torch, deps["model.exec@1"].model, config, deps["platform.device@1"])
            self.graph_runner = graph

            def close():
                graph.close()
                self.graph_runner = None

            return Bound(graph, close, graph.capture)

        def bind_step(deps):
            self.step_executor = StepExecutor(rank, self.batch_builder.prepare_prefill, self.batch_builder.prepare_decode,
                                              self.batch_builder.prepare_sample, self.run_model,
                                              deps["sample.tokens@1"], reset_context)

            def close():
                self.step_executor = None

            return Bound(self.step_executor, close)

        default_dtype = torch.get_default_dtype()
        factories = {
            CUDA_PLATFORM.id: bind_platform,
            CUDA_DEVICE.id: bind_device,
            BATCH.id: bind_batch,
            CUDA_GQA.id: lambda _: Bound(CUDAAttentionOps()),
            LOCAL_FFN.id: lambda _: Bound(LocalFFNExecutor()),
            DENSE_OPS.id: lambda _: Bound(TorchDense(F)),
            COLLECTIVE.id: lambda _: Bound(TorchCollective(dist)),
            POINTWISE.id: lambda _: Bound(TorchPointwise()),
            MODEL_WEIGHTS.id: bind_weights,
            MODEL_EXEC.id: bind_model_exec,
            SAMPLER.id: lambda _: Bound(Sampler()),
            PHYSICAL_KV.id: bind_kv,
            STEP.id: bind_step,
        }
        if not self.enforce_eager:
            factories[CUDA_GRAPH.id] = bind_graph
        self.platform_atoms = Bindings(cuda_execution_plan(self.enforce_eager), factories)
        try:
            self.platform_atoms.start()
            self.platform = self.platform_atoms.get("platform.cuda.lifecycle@1")
        finally:
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name=shared_memory_name(config.instance_id, config.engine_generation), create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=shared_memory_name(config.instance_id, config.engine_generation))
                self.loop()

    def runtime_snapshot(self):
        result = self.platform_atoms.snapshot()
        result["rank"] = self.rank
        result["generation"] = self.config.engine_generation
        return result

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        self.platform_atoms.close()
        self.model = None

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        self.device.empty_cache()
        self.device.reset_peak()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        self.device.empty_cache()

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        graph = self.graph_runner
        if is_prefill or graph is None or not graph.supports(input_ids.size(0)):
            return self.model_executor.logits(self.model_executor.forward(input_ids, positions))
        return self.model_executor.logits(graph.replay(input_ids, positions, get_context()))

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        if self.step_executor is not None:
            return self.step_executor(seqs, is_prefill)
        # Initialization warmup precedes physical KV allocation and graph capture.
        return execute_step(seqs, is_prefill, self.rank, self.batch_builder.prepare_prefill, self.batch_builder.prepare_decode,
                            self.batch_builder.prepare_sample, self.run_model, self.sampler, reset_context)

