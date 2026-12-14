import math
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from nanoxpu.platform import CUDAPlatform, CUDADeviceOps
from nanoxpu.atoms import Bound, change_plan, resolve
from nanoxpu.atom_registry import bind_registered, select_factories
from nanoxpu.atom_catalog import CUDA_PLATFORM, CUDA_DEVICE, CUDA_GQA, LOCAL_FFN, DENSE_OPS, COLLECTIVE, POINTWISE, MODEL_WEIGHTS, MODEL_EXEC, SAMPLER, PHYSICAL_KV, CUDA_GRAPH, BATCH, WARMUP, STEP, TP_CHANNEL, worker_execution_plan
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
from nanoxpu.engine.rank_change import coordinate, participate, receive, ChangeUncertain
from nanoxpu.change_journal import ChangeJournal, process_stamp, require_stopped
from nanoxpu.source_snapshot import stage_provider, add_snapshots, SnapshotFactory
from nanoxpu.deployment.state import state_root
from time import monotonic
from uuid import uuid4
from nanoxpu.kv.storage import PagedKVPool
from nanoxpu.engine.cuda_graph import CUDAGraphRunner

from nanoxpu.config import Config, config_store
from nanoxpu.kernel_catalog import KernelCatalog, KernelSpec, KernelRequest
from nanoxpu.utils.hashing import sha256_file
from nanoxpu.engine.sequence import Sequence
from nanoxpu.execution_epoch import StepEpoch
from nanoxpu.models.qwen3 import Qwen3ForCausalLM
from nanoxpu.layers.sampler import Sampler
from nanoxpu.utils.loader import load_model


class ModelRunner:
    completed_steps = 0

    def __init__(self, config: Config, rank: int, event: Event | list[Event], *, selected_plan=None, providers=(), change_conn=None, change_peers=(), initial_epoch=0):
        if type(initial_epoch) is not int or initial_epoch < 0:
            raise ValueError("invalid initial worker epoch")
        self.config = config
        self.context_store = config_store(config)
        self.kernel_catalog = KernelCatalog()
        hf_config = config.hf_config
        self.device = getattr(config, "device", "cuda")
        cpu = self.device == "cpu"
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.step_executor = None
        self.channel = None
        self._change_capacity = None
        self.change_conn, self.change_peers = change_conn, tuple(change_peers)
        self.change_failed = False
        self.change_journal = ChangeJournal.for_instance(config.instance_id) if rank == 0 else None
        if self.world_size > 1 and ((rank == 0 and len(self.change_peers) != self.world_size - 1) or
                                    (rank != 0 and change_conn is None)):
            raise ValueError("TP ranks require private change acknowledgement channels")

        def bind_platform(deps):
            deps.context.config("distributed_port")
            deps.context.config("tensor_parallel_size")
            platform = CUDAPlatform(torch, dist)
            return Bound(platform, platform.close, lambda: platform.start(config, rank))

        def bind_device(deps):
            deps.context.flags.set("device", deps.context.config("device"))
            return Bound(CUDADeviceOps(deps["platform.cuda.lifecycle@1"].torch))

        def bind_batch(deps):
            block_size = deps.context.config("kvcache_block_size")
            return Bound(BatchBuilder(torch, deps["platform.device@1"], block_size))

        def bind_weights(deps):
            model_path = deps.context.config("model")
            def create():
                torch.set_default_dtype(torch.float32 if cpu else hf_config.dtype)
                torch.set_default_device(self.device)
                unbound = UnboundOperator()
                if cpu:
                    return Qwen3ForCausalLM(hf_config, unbound, unbound, deps["collective.tp@1"])
                return Qwen3ForCausalLM(hf_config, unbound, unbound)
            loader = (lambda model, path: load_model(model, path, strict=True)) if cpu else load_model
            weights = deps.context.lease_buffer("weights", lambda: ModelWeights(
                create, loader, model_path, deps["platform.device@1"].synchronize))
            return Bound(weights, start=weights.start)

        def bind_model_exec(deps):
            executor = ModelExecution(deps["model.weights@1"].model, deps["attention.gqa@1"],
                                      deps["ffn.dense@1"], deps["linear.dense@1"],
                                      deps["collective.tp@1"], deps["operator.pointwise@1"],
                                      deps["platform.device@1"].synchronize)
            return Bound(executor, executor.close, executor.start)

        def bind_warmup(deps):
            read = deps.context.config
            options = SimpleNamespace(max_num_batched_tokens=read("max_num_batched_tokens"),
                                      max_model_len=read("max_model_len"), device=read("device"),
                                      max_num_seqs=read("max_num_seqs_capacity"))
            return Bound(WorkerWarmup(options, rank, deps["platform.device@1"], deps["exec.batch@1"],
                                      deps["model.exec@1"], deps["sample.tokens@1"], torch.inference_mode))

        def bind_kv(deps):
            if deps.context.config("kvcache_block_size") != config.kvcache_block_size:
                raise ValueError("KV layout changed; restart required")
            options = {"cpu_blocks": deps.context.config("cpu_kv_blocks")} if cpu else {}
            if not cpu:
                deps.context.config("gpu_memory_utilization")
            world = deps.context.config("tensor_parallel_size")
            pool = deps.context.lease_buffer("kv_pages", lambda: PagedKVPool(
                torch, config, deps["model.weights@1"].model, world, deps["platform.device@1"],
                fixed_blocks=self._change_capacity, **options))

            def start():
                deps["exec.warmup@1"].run()
                pool.start()

            return Bound(pool, start=start)

        def bind_graph(deps):
            read = deps.context.config
            if read("enforce_eager"):
                raise ValueError("eager runtime cannot capture a graph")
            options = SimpleNamespace(max_num_seqs=read("max_num_seqs_capacity"), max_model_len=read("max_model_len"),
                                      kvcache_block_size=read("kvcache_block_size"), hf_config=hf_config)
            graph = CUDAGraphRunner(torch, deps["model.exec@1"].model, options, deps["platform.device@1"],
                                    check_capture=self.platform_atoms.capture_guard(CUDA_GRAPH.id))
            return Bound(graph, graph.close, graph.capture)

        def bind_step(deps):
            if deps.context.config("enforce_eager") != ("exec.graph@1" not in deps):
                raise ValueError("step and startup mode disagree")
            return Bound(bind_step_executor(rank, deps["exec.batch@1"], deps["model.exec@1"],
                                            deps["sample.tokens@1"], torch.inference_mode,
                                            deps.get("exec.graph@1")))

        def bind_channel(deps):
            deps.context.config("tensor_parallel_size")
            deps.context.config("distributed_port")
            channel = TPChannel(config, rank, event, deps["collective.tp@1"].barrier)
            return Bound(channel, channel.close, channel.start)

        cpu_source = Path(__file__).resolve().parents[1] / "vendor" / "cpu.py"
        cuda_source = Path(__file__).resolve().parents[1] / "vendor" / "cuda" / "attention.py"
        if cpu:
            from nanoxpu.vendor.cpu import CPUAttentionOps
            self.kernel_catalog.register(
                KernelSpec("gqa", "cpu-reference", "cpu", "*", "paged",
                           ("gqa", "causal", "paged-kv"), "builtin-1", sha256_file(cpu_source), 100),
                CPUAttentionOps)
        else:
            def create_cuda_attention():
                from nanoxpu.vendor.cuda.attention import CUDAAttentionOps
                return CUDAAttentionOps()
            self.kernel_catalog.register(
                KernelSpec("gqa", "cuda-flash", "cuda", "*", "paged",
                           ("gqa", "causal", "paged-kv", "flash-attn", "triton"),
                           "builtin-1", sha256_file(cuda_source), 100),
                create_cuda_attention)

        selection = self.kernel_catalog.select(
            KernelRequest("gqa", self.device, "*", "paged", ("gqa", "causal", "paged-kv")))
        self.gqa_lock = selection.lock()

        def bind_attention(deps):
            if (deps.context.config("device") != self.gqa_lock.spec.device
                    or (cpu and deps.context.flags.get("device") != "cpu")):
                raise ValueError("kernel lock and requested device differ")
            return Bound(self.kernel_catalog.resolve(self.gqa_lock).create())

        def bind_collective(deps):
            if deps.context.config("tensor_parallel_size") != self.world_size:
                raise ValueError("collective group size changed; restart required")
            return Bound(LocalCollective() if cpu else TorchCollective(dist))

        default_dtype = torch.get_default_dtype()
        factories = {
            CUDA_PLATFORM.id: bind_platform,
            CUDA_DEVICE.id: bind_device,
            BATCH.id: bind_batch,
            CUDA_GQA.id: bind_attention,
            LOCAL_FFN.id: lambda _: Bound(LocalFFNExecutor()),
            DENSE_OPS.id: lambda _: Bound(TorchDense(F)),
            COLLECTIVE.id: bind_collective,
            POINTWISE.id: lambda _: Bound(TorchPointwise()),
            MODEL_WEIGHTS.id: bind_weights,
            MODEL_EXEC.id: bind_model_exec,
            SAMPLER.id: lambda _: Bound(Sampler(eager=True) if cpu else Sampler()),
            WARMUP.id: bind_warmup,
            PHYSICAL_KV.id: bind_kv,
            STEP.id: bind_step,
        }
        if not self.enforce_eager:
            factories[CUDA_GRAPH.id] = bind_graph
        if self.world_size > 1:
            factories[TP_CHANNEL.id] = bind_channel
        if cpu:
            from nanoxpu.vendor.cpu import CPUDeviceOps, LocalCollective
            from nanoxpu.vendor.torch_ops import EagerTorchPointwise
            for atom in (CUDA_PLATFORM, CUDA_DEVICE, CUDA_GQA):
                del factories[atom.id]
            def bind_cpu_device(deps):
                deps.context.flags.set("device", deps.context.config("device"))
                return Bound(CPUDeviceOps())
            factories.update(cpu_device=bind_cpu_device, cpu_gqa=bind_attention)
            factories[POINTWISE.id] = lambda _: Bound(EagerTorchPointwise())
        self.default_plan = worker_execution_plan(config)
        self.default_factories = factories
        self.providers = tuple(providers)
        if self.change_journal is not None:
            previous = self.change_journal.read()
            chosen = self.default_plan if selected_plan is None else selected_plan
            if previous is not None:
                allowed = previous["phase"] == "resumed" or (
                    previous["phase"] == "recovering" and
                    previous.get("recovery_generation") == config.engine_generation)
                if previous["phase"] == "resumed":
                    require_stopped(previous.get("processes", ()))
                expected = (previous.get("recovery_identity") if previous["phase"] == "recovering"
                            else previous["identity"])
                if not allowed or expected != chosen.identity:
                    raise RuntimeError("durable change requires explicit recovery or matching selected plan")
        self.platform_atoms = bind_registered(self.default_plan, factories,
                                             selected=selected_plan, alternatives=providers,
                                             config_store=self.context_store)
        try:
            self.platform_atoms.start()
            self.platform_atoms.epoch = initial_epoch
            if not cpu:
                self.platform = self.platform_atoms.get("platform.cuda.lifecycle@1")
            self.step_executor = self.platform_atoms.reference("exec.step@1")
            if self.world_size > 1:
                self.channel = self.platform_atoms.get("worker.tp_channel@1")
        finally:
            torch.set_default_device("cpu")
            torch.set_default_dtype(default_dtype)

        if self.world_size > 1 and rank > 0:
            self.loop()

    def _apply_local(self, target, *, base_identity, verify, empty, before_commit=lambda: None, base_epoch=None):
        """Single-rank empty apply of registered execution providers.

        Host owns admission and allocator emptiness. Device sync is performed
        here, and the physical KV pool, if rebuilt, must keep its old capacity.
        Native platform, weight structure and TP IPC changes require restart.
        """
        runtime = self.platform_atoms
        runtime._check_owner()
        if self.change_failed:
            raise RuntimeError("worker change outcome uncertain; restart required")
        if empty() is not True:
            raise RuntimeError("worker apply requires an empty engine")
        target, factories = select_factories(self.default_plan, self.default_factories,
                                            selected=target, alternatives=self.providers)
        impact = self._change_impact(target)
        if impact["action"] == "restart_group":
            raise ValueError("change requires verified execution-group restart")
        replacements = {key: factories[key] for key in impact["changed_atoms"]}
        device = runtime.get("platform.device@1")
        self._change_capacity = self.config.num_kvcache_blocks
        old_dtype = torch.get_default_dtype()
        try:
            # Restore allocation context for KV/graph reconstruction; ordinary
            # steady-state execution uses explicit device upload.
            device_name = getattr(self, "device", "cuda")
            torch.set_default_device(device_name)
            torch.set_default_dtype(torch.float32 if device_name == "cpu" else self.config.hf_config.dtype)

            def quiesce():
                if empty() is not True:
                    return False
                try:
                    device.synchronize()
                except BaseException:
                    self.change_failed = True
                    raise
                return True

            def check(values):
                return self.config.num_kvcache_blocks == self._change_capacity and verify(values) is True

            return runtime.apply(target, base_identity=base_identity, replacements=replacements,
                                 quiesce=quiesce, verify=check,
                                 rebuild_empty_state=("physical_kv",), before_commit=before_commit, base_epoch=base_epoch)
        finally:
            torch.set_default_device("cpu")
            torch.set_default_dtype(old_dtype)
            self._change_capacity = None
            self.step_executor = runtime.reference("exec.step@1") if self.apply_healthy() else None

    def apply_healthy(self, identity=None):
        runtime = self.platform_atoms
        return (not self.change_failed and runtime.ready and
                (identity is None or runtime.plan.identity == identity))

    def stage_source(self, atom_id, path, *, entry="build"):
        """Local trusted operator only; staging does not change active execution."""
        self.platform_atoms._check_owner()
        if self.rank != 0 or not self.apply_healthy():
            raise RuntimeError("source staging requires healthy rank zero")
        current = self.platform_atoms.plan
        atom = next((a for a in current.atoms if a.id == atom_id), None)
        if atom is None:
            raise ValueError("unknown worker atom")
        provider = stage_provider(atom, path, state_root() / "provider-snapshots", entry=entry)
        target = resolve(tuple(provider.atom if a.id == atom_id else a for a in current.atoms),
                         current.capabilities)
        previous = self.providers
        self.providers = add_snapshots(previous, (provider,))
        try:
            self.plan_change(target, current.identity)
        except BaseException:
            self.providers = previous
            raise
        return target

    def plan_change(self, target, base_identity):
        if self.rank != 0 or not self.apply_healthy():
            raise RuntimeError("only healthy rank zero may coordinate a change")
        self.platform_atoms._check_owner()
        if base_identity != self.platform_atoms.plan.identity:
            raise ValueError("stale atom plan identity")
        select_factories(self.default_plan, self.default_factories,
                         selected=target, alternatives=self.providers)
        return self._change_impact(target)

    def _change_impact(self, target):
        impact = change_plan(self.platform_atoms.plan, target)
        affected = set(impact["affected_atoms"])
        restart = bool(affected & {"cuda_platform", "cuda_device", "cpu_device", "collective", "model_weights", "tp_channel"}
                       or "physical_kv" in impact["changed_atoms"]
                       or (self.world_size > 1 and affected - {"step"}))
        operations = []
        if restart:
            operations.append("restart_group")
        else:
            if affected:
                operations.append("reload_logic")
            if "physical_kv" in affected:
                operations.append("rebuild_empty_kv")
            if impact["invalidate_artifacts"]:
                operations.append("rebuild_artifacts")
        return {**impact, "operations": operations,
                "action": "restart_group" if restart else ("empty_apply" if affected else "no_change")}

    def _prepare_change(self, target, base, providers, empty):
        runtime = self.platform_atoms
        runtime._check_owner()
        if not self.apply_healthy(base) or empty() is not True:
            return False
        select_factories(self.default_plan, self.default_factories, selected=target, alternatives=providers)
        if self._change_impact(target)["action"] != "empty_apply":
            return False
        try:
            runtime.get("platform.device@1").synchronize()
        except BaseException:
            self.change_failed = True
            raise
        return True

    def apply_atoms(self, target, *, base_identity, verify, empty, timeout=30, trials=None, base_epoch=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("positive finite change timeout required")
        if not callable(verify):
            raise TypeError("independent candidate verifier required")
        impact = self.plan_change(target, base_identity)
        if impact["action"] == "restart_group":
            raise ValueError("change requires verified execution-group restart")
        if empty() is not True:
            raise RuntimeError("worker apply requires an empty engine")
        if not impact["affected_atoms"]:
            return impact
        current_epoch = self.platform_atoms.epoch
        if base_epoch is None:
            base_epoch = current_epoch
        if type(base_epoch) is not int or base_epoch != current_epoch:
            raise ValueError("stale worker epoch")
        if self.world_size == 1 and getattr(self, "change_journal", None) is None:
            return self._apply_local(target, base_identity=base_identity, verify=verify,
                                     empty=empty, base_epoch=base_epoch)
        # Validate serialization and bounded command size before any rank is
        # notified. An invalid verifier must not strand a healthy group.
        snapshots = tuple(p for p in self.providers if isinstance(p.factory, SnapshotFactory))
        if self.world_size > 1:
            self.channel.encode("_rank_change", target, base_identity, verify, "0" * 32, timeout, base_epoch,
                                self.step_epoch, snapshots)
        processes = [report["process"] for report in self.inspect_group()]
        step = self.step_epoch
        try:
            return coordinate(getattr(self, "change_peers", ()), base=base_identity, target=target.identity,
                              base_epoch=base_epoch, current_epoch=lambda: self.platform_atoms.epoch,
                              prepare=lambda: self.step_epoch == step and self._prepare_change(
                                  target, base_identity, self.providers, empty),
                              dispatch=lambda tx, deadline, epoch: self.write_shm(
                                  "_rank_change", target, base_identity, verify, tx, deadline,
                                  epoch, step, snapshots) if self.world_size > 1 else None,
                              apply=lambda barrier: self._apply_local(
                                  target, base_identity=base_identity, verify=verify, empty=empty,
                                  before_commit=barrier, base_epoch=base_epoch),
                              healthy=self.apply_healthy, timeout=timeout, journal=self.change_journal,
                              generation=self.config.engine_generation, trials=trials, step_epoch=step.number,
                              plans=(self.platform_atoms.plan.public_dict(), target.public_dict()), processes=processes)
        except ChangeUncertain:
            self.change_failed = True
            self.step_executor = None
            raise

    def _rank_change(self, target, base_identity, verify, txid, timeout, base_epoch, step, snapshots=()):
        if self.rank == 0:
            raise RuntimeError("rank zero is the change coordinator")
        def prepare():
            self.step_epoch.require(step)
            providers = add_snapshots(self.providers, snapshots)
            return self._prepare_change(target, base_identity, providers, lambda: True)

        def apply(barrier):
            self.providers = add_snapshots(self.providers, snapshots)
            return self._apply_local(target, base_identity=base_identity,
                                     verify=verify, empty=lambda: True, before_commit=barrier,
                                     base_epoch=base_epoch)
        try:
            participate(self.change_conn, txid, base_identity, target.identity, apply,
                        self.apply_healthy, timeout, base_epoch=base_epoch,
                        current_epoch=lambda: self.platform_atoms.epoch, prepare=prepare)
        except BaseException:
            self.change_failed = True
            self.step_executor = None
            raise

    def inspect_group(self, timeout=10):
        """Read matching identities from all TP ranks at their command safe point."""
        self.platform_atoms._check_owner()
        if self.rank != 0 or not self.apply_healthy():
            raise RuntimeError("worker group is unavailable")
        local = self.runtime_snapshot()
        if self.world_size == 1:
            return [local]
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("positive inspection timeout required")
        txid = uuid4().hex
        deadline = monotonic() + timeout
        try:
            self.write_shm("_rank_snapshot", txid)
            snapshots = [local]
            for rank, peer in enumerate(self.change_peers, 1):
                reply = receive(peer, deadline)
                if (not isinstance(reply, tuple) or len(reply) != 3 or
                    reply[:2] != (txid, "snapshot")):
                    raise ChangeUncertain("invalid rank snapshot acknowledgement")
                snapshot = reply[2]
                if (type(snapshot["rank"]) is not int or snapshot["rank"] != rank
                    or snapshot["generation"] != local["generation"] or type(snapshot["epoch"]) is not int
                    or snapshot["plan_identity"] != local["plan_identity"] or snapshot["epoch"] != local["epoch"]
                    or type(snapshot["completed_steps"]) is not int
                    or snapshot["completed_steps"] != local["completed_steps"] or snapshot["ready"] is not True
                    or snapshot["change_failed"] is not False):
                    raise ChangeUncertain("rank identities or health do not match")
                snapshots.append(snapshot)
            return snapshots
        except BaseException:
            # An unread ACK cannot be allowed to contaminate a future transaction.
            self.change_failed = True
            self.step_executor = None
            raise

    def _rank_snapshot(self, txid):
        if self.rank == 0:
            raise RuntimeError("snapshot request is rank-local")
        self.change_conn.send((txid, "snapshot", self.runtime_snapshot()))

    def plan_kernel_locks(self, plan):
        builtin = next(a for a in self.default_plan.atoms if "attention.gqa@1" in a.provides)
        return {"gqa": self.gqa_lock.identity} if builtin in plan.atoms else {}

    def runtime_snapshot(self):
        result = self.platform_atoms.snapshot()
        result["completed_steps"] = self.completed_steps
        result["rank"] = self.rank
        result["process"] = process_stamp()
        result["generation"] = self.config.engine_generation
        result["change_failed"] = self.change_failed
        result["config_epoch"] = self.context_store.epoch
        result["config_reads"] = {atom.id: self.context_store.audit_reader(atom.id)
                                  for atom in self.platform_atoms.plan.atoms}
        result["kernel_locks"] = self.plan_kernel_locks(self.platform_atoms.plan)
        return result

    def exit(self):
        if self.change_failed:
            raise RuntimeError("uncertain TP group cannot run collective teardown; process exit required")
        self.platform_atoms.close()
        for conn in (*self.change_peers, self.change_conn):
            if conn is not None:
                conn.close()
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
        if self.change_failed:
            raise RuntimeError("worker change failed; process restart required")
        if method_name not in ("run", "exit", "_rank_change", "_rank_snapshot"):
            raise ValueError("unsupported worker command")
        if method_name == "run":
            self.step_epoch.next().require(args[2] if len(args) == 3 else None)
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    @property
    def step_epoch(self):
        return StepEpoch(self.config.engine_generation, self.completed_steps)

    def run(self, seqs: list[Sequence], is_prefill: bool, step: StepEpoch) -> list[int]:
        if not self.apply_healthy() or self.step_executor is None:
            raise RuntimeError("worker composition unavailable")
        self.step_epoch.next().require(step)
        result = self.step_executor(seqs, is_prefill)
        self.completed_steps = step.number
        return result
