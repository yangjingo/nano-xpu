"""Capture reproducible trials and verify them in a fresh Nano-XPU process."""
from copy import deepcopy
import hashlib
from nanoxpu.runtime_identity import package_versions
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from nanoxpu.deployment.state import atomic_json
from nanoxpu.utils.hashing import sha256_file


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def startup_fields(startup):
    """Diagnostic hashes, never a substitute for the complete startup digest."""
    fields = {k: digest(v) for k, v in startup.items() if k != "hardware"}
    fields.update({"hardware." + k: digest(v) for k, v in startup["hardware"].items()})
    return fields


def validate_recovery(context, trials, startup, launch):
    """Reject drift before claiming the journal; report names, not model or host values."""
    mismatch = []
    if startup is None or context.get("startup") != digest(startup):
        recorded = context.get("fields", {})
        if startup is not None and recorded:
            mismatch.extend(k for k, v in startup_fields(startup).items() if recorded.get(k) != v)
        if not mismatch:
            mismatch.append("startup")
    if not trials:
        mismatch.append("trials")
    previous = context.get("launch")
    if previous != launch:
        changed = ["launch." + k for k, v in launch.items() if not isinstance(previous, dict) or previous.get(k) != v]
        mismatch.extend(changed or ["launch"])
    if mismatch:
        raise ValueError("recovery execution context mismatch: " + ", ".join(mismatch))


def startup_inputs(config, *, untracked=False):
    import torch

    package = Path(__file__).resolve().parent
    sources = {p.relative_to(package).as_posix(): sha256_file(p) for p in sorted(package.rglob("*.py"))}
    root = package.parent
    locks = {name: sha256_file(root / name) for name in (
        "pyproject.toml", "Cargo.lock", "native-build.json", "tests/requirements-real-cpu.txt",
        "tests/requirements-cpu.txt") if (root / name).is_file()}
    hardware = {"machine": platform.machine(), "processor": platform.processor(),
                "system": platform.platform(), "threads": torch.get_num_threads(),
                "cpu_capability": torch.backends.cpu.get_cpu_capability()}
    if config.device == "cuda":
        hardware["cuda"] = torch.version.cuda
        hardware["driver"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10).splitlines()
        hardware["devices"] = [str(torch.cuda.get_device_properties(i)) for i in range(config.tensor_parallel_size)]
    if untracked:
        # Offline generation need not have a chat template or the server dependencies.
        model = {p.name: sha256_file(p) for p in Path(config.model).iterdir()
                 if p.is_file() and p.suffix in (".safetensors", ".json", ".jinja", ".model", ".txt")}
    else:
        from nanoxpu.server.metadata import model_fingerprints
        model = model_fingerprints(config.model)
    return {"source": digest(sources), "model": model,
            "packages": package_versions(), "locks": locks, "python": sys.version, "hardware": hardware}


def launch_settings(config, profile):
    launch = {key: getattr(config, key) for key in (
        "device", "tensor_parallel_size", "enforce_eager", "gpu_memory_utilization", "kvcache_block_size",
        "max_num_seqs", "max_model_len", "max_num_batched_tokens", "cpu_kv_blocks")}
    launch["scheduler_policy"] = profile
    return launch


def trial_record(llm, atoms=None):
    llm._require_serving()
    if llm._trial_inputs is None:
        raise ValueError("start the engine with track_trial=True")
    if atoms is None:
        atoms = llm.inspect_atoms()
    return group_record(llm, atoms, llm._trial_inputs)


def group_record(llm, atoms, startup):
    config = llm._launch_config
    payload = {"schema_version": 1, **deepcopy(startup), "launch": launch_settings(config, llm._scheduler_profile),
               "max_num_seqs": llm.scheduler.max_num_seqs, "physical_blocks": config.num_kvcache_blocks,
               "host": atoms["host"]["plan_identity"], "scheduler": atoms["scheduler"]["plan_identity"],
               "kernel_locks": atoms["local_worker"]["kernel_locks"],
               "worker": llm.model_runner.platform_atoms.plan.public_dict()}
    return {"identity": digest(payload), "inputs": payload}


def export_trial(llm, directory):
    """Archive selected providers and publish the manifest only after verifying the copies."""
    import shutil
    from tempfile import TemporaryDirectory
    from nanoxpu.source_snapshot import restore_snapshots, SnapshotFactory

    record = llm.trial_record()
    plan = llm.model_runner.platform_atoms.plan
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary) / "trial"
        store = staged / "providers"
        store.mkdir(parents=True)
        selected = {(a.id, a.impl) for a in plan.atoms}
        for provider in llm.model_runner.providers:
            if (provider.atom.id, provider.atom.impl) not in selected:
                continue
            if not isinstance(provider.factory, SnapshotFactory):
                raise ValueError("archive requires built-in or content-addressed providers")
            source = Path(provider.factory.path)
            destination = store / source.name
            if not destination.exists():
                if source.is_dir():
                    shutil.copytree(source, destination)
                else:
                    shutil.copyfile(source, destination)
        restore_snapshots(plan, store)
        atomic_json(staged / "trial.json", record)
        staged.rename(directory)
    return directory / "trial.json"


def read_reference(path):
    reference_bytes = Path(path).read_bytes()
    cases = json.loads(reference_bytes)
    if not isinstance(cases, list) or not cases:
        raise ValueError("at least one independent reference case required")
    for case in cases:
        for key in ("input_ids", "expected_ids"):
            if not isinstance(case[key], list) or not case[key] or any(type(t) is not int or t < 0 for t in case[key]):
                raise ValueError("expected nonempty lists of token IDs")
    return cases, hashlib.sha256(reference_bytes).hexdigest()


def verify_trial(record_path, model, reference_path, receipt_path):
    """The caller supplies a trusted, independently generated greedy token reference."""
    from nanoxpu import LLM, SamplingParams

    paths = [Path(p).resolve() for p in (record_path, reference_path, receipt_path)]
    if len(set(paths)) != 3:
        raise ValueError("trial, reference and receipt require distinct paths")
    record = json.loads(paths[0].read_text(encoding="utf-8"))
    inputs = record["inputs"]
    if digest(inputs) != record["identity"] or inputs["schema_version"] != 1:
        raise ValueError("trial identity mismatch")
    cases, reference_hash = read_reference(paths[1])
    for case in cases:
        if len(case["input_ids"]) + len(case["expected_ids"]) > inputs["launch"]["max_model_len"]:
            raise ValueError("reference exceeds trial context")
    if paths[2].exists():
        raise ValueError("use a new receipt path for this verification")
    import torch
    torch.set_num_threads(inputs["hardware"]["threads"])
    store = paths[0].parent / "providers"
    llm = LLM(str(model), worker_manifest=inputs["worker"], worker_snapshot_store=store,
              track_trial=True, **inputs["launch"])
    try:
        llm.apply_config("max_num_seqs", inputs["max_num_seqs"], base_epoch=0)
        if llm.trial_record()["identity"] != record["identity"]:
            raise ValueError("cold runtime differs from recorded trial")
        for case in cases:
            params = SamplingParams(temperature=0, max_tokens=len(case["expected_ids"]))
            result, = llm.generate([case["input_ids"]], params, use_tqdm=False)
            if result["token_ids"] != case["expected_ids"]:
                raise ValueError("cold greedy token IDs differ from independent reference")
        llm.scheduler.block_manager.invalidate_idle_prefixes()
        prompts = [case["input_ids"] for case in cases]
        params = [SamplingParams(temperature=0, max_tokens=len(case["expected_ids"])) for case in cases]
        for _ in range(2):
            outputs = llm.generate(prompts, params, use_tqdm=False)
            if [result["token_ids"] for result in outputs] != [case["expected_ids"] for case in cases]:
                raise ValueError("cold batch or repeated prefix differs from independent reference")
    finally:
        llm.exit()
    receipt = {"identity": record["identity"], "reference_sha256": reference_hash,
               "cases": len(cases), "pid": os.getpid(), "status": "cold_verified"}
    atomic_json(paths[2], receipt)
    return receipt
