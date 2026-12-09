"""Implemented atom catalog. Does not import device libraries."""
from dataclasses import replace
from nanoxpu.atoms import Atom, resolve

BLOCKS = Atom("blocks", "state", "nanoxpu.engine.block_manager.BlockManager",
              ("kv.blocks@1",), owner="scheduler", tests=("tests/engine",), sources=("nanoxpu/engine/block_manager.py",))
PREFILL = Atom("prefill", "logic", "nanoxpu.engine.policy.FCFSPrefill",
               ("sched.prefill@1",), tests=("tests/engine",), sources=("nanoxpu/engine/policy.py",))
GREEDY_PREFILL = replace(PREFILL, impl="nanoxpu.engine.policy.GreedyPrefill")
REQUESTS = Atom("requests", "state", "nanoxpu.engine.request_state.RequestState",
                ("sched.requests@1",), owner="scheduler", tests=("tests/engine",), sources=("nanoxpu/engine/request_state.py", "nanoxpu/engine/sequence.py"))
DECODE = Atom("decode", "logic", "nanoxpu.engine.policy.FCFSDecode",
              ("sched.decode@1",), tests=("tests/engine",), sources=("nanoxpu/engine/policy.py",))
SCHEDULER = Atom("scheduler", "logic", "nanoxpu.engine.scheduler.Scheduler",
                 ("sched.step@1",), ("kv.blocks@1", "sched.prefill@1", "sched.requests@1", "sched.decode@1"), tests=("tests/engine",), sources=("nanoxpu/engine/scheduler.py",))


def scheduler_plan(policy=PREFILL, decode=DECODE):
    return resolve((BLOCKS, policy, REQUESTS, decode, SCHEDULER))


def scheduler_profile_plan(name="fcfs"):
    profiles = {"fcfs": PREFILL, "greedy": GREEDY_PREFILL}
    if name not in profiles:
        raise ValueError("unknown scheduler profile")
    return scheduler_plan(profiles[name])


CUDA_PLATFORM = Atom("cuda_platform", "state", "nanoxpu.platform.CUDAPlatform",
                     ("platform.cuda.lifecycle@1",), owner="model-runner",
                     capabilities=("cuda",), tests=("tests/test_atoms.py",), sources=("nanoxpu/platform.py",))


CUDA_DEVICE = Atom("cuda_device", "logic", "nanoxpu.platform.CUDADeviceOps",
                   ("platform.device@1",), ("platform.cuda.lifecycle@1",),
                   capabilities=("cuda",), tests=("tests/test_device_atom.py",), sources=("nanoxpu/platform.py",))


def cuda_platform_plan():
    return resolve((CUDA_PLATFORM,), ("cuda",))


def stage_plan(model_impl: str, connector_impl: str):
    """Only an injected stage adapter is declared; this does not enable device PD."""
    model = Atom("stage_model", "state", model_impl, ("stage.model@1",),
                 owner="stage-engine", tests=("tests/engine/test_stage_engine.py",))
    sched = Atom("stage_scheduler", "logic", "nanoxpu.engine.scheduler.Scheduler",
                 ("stage.scheduler@1",), ("stage.model@1",), tests=("tests/engine",))
    transport = Atom("stage_transport", "state", connector_impl, ("kv.transfer@1",),
                     ("stage.model@1", "stage.scheduler@1"), owner="stage-engine",
                     tests=("tests/kv", "tests/engine/test_stage_engine.py"),
                     sources=("nanoxpu/kv/connector.py", "nanoxpu/kv/descriptor.py"))
    quarantine = Atom("stage_quarantine", "state", "nanoxpu.kv.quarantine.StageQuarantine",
                      ("kv.quarantine@1",), ("kv.transfer@1", "stage.model@1", "stage.scheduler@1"),
                      owner="stage-engine", tests=("tests/engine/test_stage_engine.py",),
                      sources=("nanoxpu/kv/quarantine.py",))
    lease = Atom("stage_lease", "state", "nanoxpu.kv.leases.LeaseTable",
                 ("kv.lease@1",), ("kv.transfer@1", "stage.scheduler@1", "kv.quarantine@1"),
                 owner="stage-engine", tests=("tests/kv", "tests/engine/test_stage_engine.py"), sources=("nanoxpu/kv/leases.py",))
    return resolve((model, sched, transport, quarantine, lease))


CUDA_GQA = Atom("cuda_gqa", "logic", "nanoxpu.vendor.cuda.attention.CUDAAttentionOps",
                ("attention.gqa@1",), ("platform.cuda.lifecycle@1",),
                capabilities=("cuda",), tests=("tests/test_attention_atoms.py",), sources=("nanoxpu/vendor/cuda/attention.py", "nanoxpu/layers/attention_ops.py", "nanoxpu/layers/attention.py"))


LOCAL_FFN = Atom("local_ffn", "logic", "nanoxpu.layers.ffn_executor.LocalFFNExecutor",
                 ("ffn.dense@1",), tests=("tests/test_ffn_atom.py",), sources=("nanoxpu/layers/ffn_executor.py",))


DENSE_OPS = Atom("dense_ops", "logic", "nanoxpu.layers.dense_ops.TorchDense",
                 ("linear.dense@1",), ("platform.cuda.lifecycle@1",),
                 capabilities=("cuda",), tests=("tests/test_dense_atoms.py",), sources=("nanoxpu/layers/dense_ops.py", "nanoxpu/layers/linear.py", "nanoxpu/layers/embed_head.py"))
COLLECTIVE = Atom("collective", "logic", "nanoxpu.layers.dense_ops.TorchCollective",
                  ("collective.tp@1",), ("platform.cuda.lifecycle@1",),
                  capabilities=("cuda",), tests=("tests/test_dense_atoms.py",), sources=("nanoxpu/layers/dense_ops.py", "nanoxpu/layers/linear.py", "nanoxpu/layers/embed_head.py"))


POINTWISE = Atom("pointwise", "logic", "nanoxpu.vendor.torch_ops.TorchPointwise",
                 ("operator.pointwise@1",), ("platform.cuda.lifecycle@1",),
                 capabilities=("cuda",), tests=("tests/test_pointwise_atom.py",), sources=("nanoxpu/vendor/torch_ops.py", "nanoxpu/layers/pointwise_ops.py", "nanoxpu/layers/activation.py", "nanoxpu/layers/layernorm.py", "nanoxpu/layers/rotary_embedding.py"))


BATCH = Atom("batch", "logic", "nanoxpu.engine.batch.BatchBuilder",
             ("exec.batch@1",), ("platform.device@1",),
             tests=("tests/test_batch_atom.py",), sources=("nanoxpu/engine/batch.py", "nanoxpu/utils/context.py"))


MODEL_WEIGHTS = Atom("model_weights", "state", "nanoxpu.engine.weights.ModelWeights",
                     ("model.weights@1",), ("platform.cuda.lifecycle@1", "platform.device@1"),
                     owner="model-runner", capabilities=("cuda",),
                     tests=("tests/test_weight_atom.py", "tests/test_model_atom_wiring.py"), sources=("nanoxpu/engine/weights.py", "nanoxpu/models/qwen3.py", "nanoxpu/utils/loader.py", "nanoxpu/layers/linear.py", "nanoxpu/layers/embed_head.py", "nanoxpu/layers/layernorm.py", "nanoxpu/layers/rotary_embedding.py"))


MODEL_EXEC = Atom("model_exec", "logic", "nanoxpu.engine.model_execution.ModelExecution",
                  ("model.exec@1",), ("model.weights@1", "attention.gqa@1", "ffn.dense@1",
                                     "linear.dense@1", "collective.tp@1", "operator.pointwise@1", "platform.device@1"),
                  tests=("tests/test_model_execution_atom.py",), sources=("nanoxpu/engine/model_execution.py", "nanoxpu/models/qwen3.py"))


SAMPLER = Atom("sampler", "logic", "nanoxpu.layers.sampler.Sampler",
               ("sample.tokens@1",), ("platform.cuda.lifecycle@1",),
               capabilities=("cuda",), tests=("tests/test_step_atom.py",), sources=("nanoxpu/layers/sampler.py",))


WARMUP = Atom("warmup", "logic", "nanoxpu.engine.warmup.WorkerWarmup",
              ("exec.warmup@1",), ("platform.device@1", "exec.batch@1", "model.exec@1", "sample.tokens@1"),
              tests=("tests/test_worker_composition.py",), sources=("nanoxpu/engine/warmup.py",))


PHYSICAL_KV = Atom("physical_kv", "state", "nanoxpu.kv.storage.PagedKVPool",
                   ("kv.physical@1",), ("platform.device@1", "model.weights@1", "exec.warmup@1"),
                   owner="model-runner", capabilities=("cuda",), tests=("tests/test_physical_kv_atom.py",), sources=("nanoxpu/kv/storage.py",))


CUDA_GRAPH = Atom("cuda_graph", "artifact", "nanoxpu.engine.cuda_graph.CUDAGraphRunner",
                  ("exec.graph@1",), ("platform.cuda.lifecycle@1", "model.exec@1", "kv.physical@1", "platform.device@1"),
                  owner="model-runner", capabilities=("cuda",), tests=("tests/test_graph_atom.py",), sources=("nanoxpu/engine/cuda_graph.py",))


STEP = Atom("step", "logic", "nanoxpu.engine.step.StepExecutor",
            ("exec.step@1",), ("model.exec@1", "sample.tokens@1", "kv.physical@1", "platform.device@1", "exec.batch@1"),
            tests=("tests/test_step_atom.py",), sources=("nanoxpu/engine/step.py",))


TP_CHANNEL = Atom("tp_channel", "state", "nanoxpu.engine.tp_channel.TPChannel",
                  ("worker.tp_channel@1",), ("collective.tp@1", "exec.step@1"),
                  owner="model-runner", capabilities=("cuda", "tp"),
                  tests=("tests/test_tp_channel_atom.py",), sources=("nanoxpu/engine/tp_channel.py", "nanoxpu/engine/identity.py", "nanoxpu/engine/rank_change.py"), startup_only=("exec.step@1",))


def cuda_execution_plan(enforce_eager=True, world_size=1):
    atoms = (CUDA_PLATFORM, CUDA_DEVICE, CUDA_GQA, LOCAL_FFN, DENSE_OPS, COLLECTIVE, POINTWISE, BATCH, MODEL_WEIGHTS, MODEL_EXEC, SAMPLER, WARMUP, PHYSICAL_KV)
    if enforce_eager:
        atoms += (STEP,)
    else:
        graph_step = replace(STEP, requires=STEP.requires + ("exec.graph@1",))
        atoms += (CUDA_GRAPH, graph_step)
    if world_size > 1:
        return resolve(atoms + (TP_CHANNEL,), ("cuda", "tp"))
    return resolve(atoms, ("cuda",))


def host_plan():
    """Host scope; scheduler and rank-local worker have their own nested plans."""
    workers = Atom("host_workers", "state", "nanoxpu.engine.process_lifecycle.WorkerProcesses",
                   ("host.workers@1",), owner="llm-engine",
                   tests=("tests/engine/test_process_lifecycle.py",),
                   sources=("nanoxpu/engine/process_lifecycle.py",))
    runner = Atom("host_runner", "state", "nanoxpu.engine.model_runner.ModelRunner",
                  ("host.runner@1",), ("host.workers@1",), owner="llm-engine",
                  tests=("tests/test_host_atoms.py",), sources=("nanoxpu/engine/model_runner.py",))
    tokenizer = Atom("host_tokenizer", "state", "transformers.AutoTokenizer",
                     ("host.tokenizer@1",), ("host.runner@1",), owner="llm-engine",
                     tests=("tests/test_host_atoms.py",))
    scheduler = Atom("host_scheduler", "logic", "nanoxpu.engine.scheduler.Scheduler",
                     ("host.scheduler@1",), ("host.runner@1", "host.tokenizer@1"),
                     tests=("tests/engine",), sources=("nanoxpu/engine/scheduler.py",))
    step = Atom("host_step", "logic", "nanoxpu.engine.host_step.HostStep",
                ("host.step@1",), ("host.runner@1", "host.scheduler@1"),
                tests=("tests/test_host_atoms.py",),
                sources=("nanoxpu/engine/host_step.py", "nanoxpu/engine/llm_engine.py"))
    return resolve((workers, runner, tokenizer, scheduler, step))


def topology_plan(mode):
    implementations = {"colocated": "ColocatedTopology", "disaggregated": "PDTopology"}
    if mode not in implementations:
        raise ValueError("unsupported architecture topology")
    topology = Atom("topology", "logic", "nanoxpu.deployment.topology." + implementations[mode],
                    ("architecture.topology@1",), tests=("tests/deployment/test_planner.py",),
                    sources=("nanoxpu/deployment/topology.py",))
    router = Atom("router_adapter", "logic", "nanoxpu.deployment.router.RouterAdapter",
                  ("router.adapter@1",), ("architecture.topology@1",),
                  tests=("tests/deployment/test_controller.py",),
                  sources=("nanoxpu/deployment/router.py",))
    return resolve((topology, router))


def control_plan(mode):
    ledger = Atom("deployment_ledger", "state", "nanoxpu.deployment.ledger.DeploymentLedger",
                  ("control.ledger@1",), owner="controller",
                  tests=("tests/deployment/test_controller.py",),
                  sources=("nanoxpu/deployment/ledger.py", "nanoxpu/deployment/state.py"))
    transport = Atom("deployment_rpc", "logic", "nanoxpu.deployment.ssh.SSHExecutor",
                     ("control.rpc@1",), tests=("tests/deployment/test_controller.py",),
                     sources=("nanoxpu/deployment/ssh.py",))
    http = Atom("readiness", "state", "nanoxpu.deployment.readiness.ReadinessClient",
                ("control.http@1",), owner="controller", tests=("tests/deployment/test_controller.py",),
                sources=("nanoxpu/deployment/readiness.py",))
    controller = Atom("controller", "logic", "nanoxpu.deployment.controller.Controller",
                      ("control.deploy@1",), ("control.ledger@1", "control.rpc@1",
                       "control.http@1", "architecture.topology@1", "router.adapter@1"),
                      tests=("tests/deployment/test_controller.py",),
                      sources=("nanoxpu/deployment/controller.py",))
    return resolve(topology_plan(mode).atoms + (ledger, transport, http, controller))


def frontend_plan():
    gate = Atom("admission_gate", "state", "nanoxpu.server.admission.AdmissionGate",
                ("frontend.gate@1",), owner="event-loop", tests=("tests/server/test_app.py",),
                sources=("nanoxpu/server/admission.py",))
    executor = Atom("engine_executor", "state", "concurrent.futures.ThreadPoolExecutor",
                    ("frontend.executor@1",), owner="event-loop", tests=("tests/server/test_app.py",))
    codec = Atom("request_codec", "logic", "nanoxpu.server.codec.RequestCodec",
                 ("frontend.codec@1",), tests=("tests/server/test_stage_http.py",),
                 sources=("nanoxpu/server/codec.py", "nanoxpu/server/schema.py"))
    service = Atom("engine_service", "logic", "nanoxpu.server.app.EngineService",
                   ("frontend.service@1",), ("frontend.gate@1", "frontend.executor@1", "frontend.codec@1"),
                   tests=("tests/server/test_app.py",), sources=("nanoxpu/server/app.py",))
    return resolve((gate, executor, codec, service))


def service_engine_plan(engine_impl):
    engine = Atom("service_engine", "state", engine_impl, ("service.engine@1",), owner="engine-thread",
                  tests=("tests/server/test_engine.py", "tests/engine/test_stage_engine.py"),
                  sources=("nanoxpu/server/engine.py", "nanoxpu/engine/stage_engine.py"))
    metadata = Atom("service_capabilities", "logic", "nanoxpu.server.metadata.Capabilities",
                    ("service.capabilities@1",), ("service.engine@1",),
                    tests=("tests/server/test_stage_http.py",),
                    sources=("nanoxpu/server/metadata.py",))
    return resolve((engine, metadata))


def planning_plan(mode):
    planner = Atom("launch_planner", "logic", "nanoxpu.deployment.planner.LaunchPlanner",
                   ("control.plan@1",), ("router.adapter@1",),
                   tests=("tests/deployment/test_planner.py",),
                   sources=("nanoxpu/deployment/planner.py",))
    return resolve(topology_plan(mode).atoms + (planner,))


def node_plan():
    root = Atom("node_root", "state", "pathlib.Path", ("node.root@1",), owner="node-rpc",
                tests=("tests/deployment/test_helper.py",))
    actions = tuple(Atom("node_" + name, "logic", "nanoxpu.deployment.helper." + name,
                         ("node." + name + "@1",),
                         ("node.status@1",) if name == "start" else (),
                         tests=("tests/deployment/test_helper.py",),
                         sources=("nanoxpu/deployment/helper.py",))
                    for name in ("preflight", "status", "start", "stop", "logs"))
    agent = Atom("node_agent", "logic", "nanoxpu.deployment.helper.NodeAgent",
                 ("node.dispatch@1",), ("node.root@1",) + tuple(a.provides[0] for a in actions),
                 tests=("tests/deployment/test_processes.py",), sources=("nanoxpu/deployment/helper.py",))
    return resolve((root, *actions, agent))
