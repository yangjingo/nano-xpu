"""Implemented atom catalog. Does not import device libraries."""
from dataclasses import replace
from nanoxpu.atoms import change_plan, resolve
from nanoxpu.atom_manifest import read_unit


UNIT_NAMES = ("admission_gate", "batch", "blocks", "collective", "controller", "cpu_collective", "cpu_dense_ops", "cpu_device", "cpu_gqa", "cpu_model_weights", "cpu_physical_kv", "cpu_pointwise", "cpu_sampler", "cuda_device", "cuda_gqa", "cuda_graph", "cuda_platform", "decode", "dense_ops", "deployment_ledger", "deployment_rpc", "engine_executor", "engine_service", "host_runner", "host_scheduler", "host_step", "host_tokenizer", "host_workers", "launch_planner", "local_ffn", "model_exec", "model_weights", "node_agent", "node_logs", "node_preflight", "node_root", "node_snapshot", "node_start", "node_status", "node_stop", "physical_kv", "pointwise", "prefill", "prefill_greedy", "readiness", "request_codec", "requests", "router_adapter", "sampler", "scheduler", "service_capabilities", "service_engine", "stage_lease", "stage_model", "stage_quarantine", "stage_scheduler", "stage_transport", "step", "step_graph", "topology", "topology_pd", "tp_channel", "warmup",)


UNIT_NAMES += ("drain", "node_drain")


def unit(name, **overrides):
    return replace(read_unit(name), **overrides)

BLOCKS = unit("blocks")
PREFILL = unit("prefill")
GREEDY_PREFILL = unit("prefill_greedy")
REQUESTS = unit("requests")
DECODE = unit("decode")
SCHEDULER = unit("scheduler")


def scheduler_plan(policy=PREFILL, decode=DECODE):
    return resolve((BLOCKS, policy, REQUESTS, decode, SCHEDULER))


def scheduler_profile_plan(name="fcfs"):
    profiles = {"fcfs": PREFILL, "greedy": GREEDY_PREFILL}
    if name not in profiles:
        raise ValueError("unknown scheduler profile")
    return scheduler_plan(profiles[name])


CUDA_PLATFORM = unit("cuda_platform")


CUDA_DEVICE = unit("cuda_device")


def cuda_platform_plan():
    return resolve((CUDA_PLATFORM,), ("cuda",))


def stage_plan(model_impl: str, connector_impl: str):
    """Only an injected stage adapter is declared; this does not enable device PD."""
    model = unit("stage_model", impl=model_impl)
    sched = unit("stage_scheduler")
    transport = unit("stage_transport", impl=connector_impl)
    quarantine = unit("stage_quarantine")
    lease = unit("stage_lease")
    return resolve((model, sched, transport, quarantine, lease))


CUDA_GQA = unit("cuda_gqa")


LOCAL_FFN = unit("local_ffn")


DENSE_OPS = unit("dense_ops")
COLLECTIVE = unit("collective")


POINTWISE = unit("pointwise")


BATCH = unit("batch")


MODEL_WEIGHTS = unit("model_weights")


MODEL_EXEC = unit("model_exec")


SAMPLER = unit("sampler")


WARMUP = unit("warmup")


PHYSICAL_KV = unit("physical_kv")


CUDA_GRAPH = unit("cuda_graph")


STEP = unit("step")


TP_CHANNEL = unit("tp_channel")


def cuda_execution_plan(enforce_eager=True, world_size=1):
    atoms = (CUDA_PLATFORM, CUDA_DEVICE, CUDA_GQA, LOCAL_FFN, DENSE_OPS, COLLECTIVE, POINTWISE, BATCH, MODEL_WEIGHTS, MODEL_EXEC, SAMPLER, WARMUP, PHYSICAL_KV)
    if enforce_eager:
        atoms += (STEP,)
    else:
        graph_step = unit("step_graph")
        atoms += (CUDA_GRAPH, graph_step)
    if world_size > 1:
        return resolve(atoms + (TP_CHANNEL,), ("cuda", "tp"))
    return resolve(atoms, ("cuda",))


def cpu_execution_plan():
    specific = tuple(unit("cpu_" + name) for name in
                     ("device", "gqa", "collective", "dense_ops", "pointwise", "model_weights", "sampler", "physical_kv"))
    return resolve((*specific, LOCAL_FFN, BATCH, MODEL_EXEC, WARMUP, STEP), ("cpu",))


def worker_execution_plan(config):
    if getattr(config, "device", "cuda") == "cpu":
        return cpu_execution_plan()
    return cuda_execution_plan(config.enforce_eager, config.tensor_parallel_size)


def worker_change(old, target, *, tp):
    impact = change_plan(old, target, rebuild_empty_state=("physical_kv",))
    affected = set(impact["affected_atoms"])
    restart = bool(affected & {"cuda_platform", "cuda_device", "cpu_device", "collective", "model_weights", "tp_channel"}
                   or ("cpu" in old.capabilities and "warmup" in impact["changed_atoms"])
                   or any(s["action"] == "restart" for s in impact["state_actions"].values())
                   or (tp and affected - {"step"}))
    if restart:
        for state in impact["state_actions"].values():
            state["action"] = "restart"
        return {**impact, "operations": ["restart_group"], "action": "restart_group"}
    operations = ["reload_logic"] if affected else []
    if "physical_kv" in affected:
        operations.append("rebuild_empty_kv")
    if impact["invalidate_artifacts"]:
        operations.append("rebuild_artifacts")
    return {**impact, "operations": operations, "action": "empty_apply" if affected else "no_change"}


def host_plan():
    """Host scope; scheduler and rank-local worker have their own nested plans."""
    workers = unit("host_workers")
    runner = unit("host_runner")
    tokenizer = unit("host_tokenizer")
    scheduler = unit("host_scheduler")
    step = unit("host_step")
    return resolve((workers, runner, tokenizer, scheduler, step))


def topology_plan(mode):
    names = {"colocated": "topology", "disaggregated": "topology_pd"}
    if mode not in names:
        raise ValueError("unsupported architecture topology")
    topology = unit(names[mode])
    router = unit("router_adapter")
    return resolve((topology, router))


def control_plan(mode):
    ledger = unit("deployment_ledger")
    transport = unit("deployment_rpc")
    http = unit("readiness")
    controller = unit("controller")
    return resolve(topology_plan(mode).atoms + (ledger, transport, http, controller))


def frontend_plan():
    gate = unit("admission_gate")
    executor = unit("engine_executor")
    codec = unit("request_codec")
    service = unit("engine_service")
    return resolve((gate, executor, codec, unit("drain"), service))


def service_engine_plan(engine_impl):
    engine = unit("service_engine", impl=engine_impl)
    metadata = unit("service_capabilities")
    return resolve((engine, metadata))


def planning_plan(mode):
    planner = unit("launch_planner")
    return resolve(topology_plan(mode).atoms + (planner,))


def node_plan():
    root = unit("node_root")
    actions = tuple(unit("node_" + name)
                    for name in ("preflight", "status", "start", "stop", "logs", "snapshot", "drain"))
    agent = unit("node_agent")
    return resolve((root, *actions, agent))
