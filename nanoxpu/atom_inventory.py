"""Audit source ownership without importing device providers.

This is a source-boundary check, not proof of functional or hot-reload coverage.
Stable framework changes require restart rather than self-replacement.
"""
from pathlib import Path
from dataclasses import asdict, replace
from nanoxpu.atoms import change_plan, resolve
from nanoxpu.atom_manifest import read_unit

from nanoxpu.atom_catalog import (
    control_plan, cpu_execution_plan, cuda_execution_plan, frontend_plan, host_plan, node_plan,
    planning_plan, scheduler_profile_plan, service_engine_plan, stage_plan, UNIT_NAMES, worker_change,
)

STABLE_SOURCES = {
    **{f"nanoxpu/units/{name}.py": "declarative unit manifest" for name in UNIT_NAMES},
    "nanoxpu/__init__.py": "package entry",
    "nanoxpu/__main__.py": "package entry",
    "nanoxpu/llm.py": "public API facade",
    "nanoxpu/cli.py": "command entry",
    "nanoxpu/generate_cli.py": "local generation command entry",
    "nanoxpu/atom_catalog.py": "contract catalog",
    "nanoxpu/atom_inventory.py": "source audit",
    "nanoxpu/atom_manifest.py": "manifest validation",
    "nanoxpu/atom_registry.py": "trusted factory registry",
    "nanoxpu/atoms.py": "dependency and lifecycle kernel",
    "nanoxpu/change_journal.py": "durable change decision boundary",
    "nanoxpu/execution_epoch.py": "generation-scoped Scheduler and rank execution contract",
    "nanoxpu/source_snapshot.py": "trusted content-addressed source loader",
    "nanoxpu/repository_snapshot.py": "immutable Git repository snapshot loader",
    "nanoxpu/repository_impact.py": "cross-scope source impact analysis",
    "nanoxpu/repository_candidate.py": "independent repository CPU validation",
    "nanoxpu/native_build.py": "locked native build boundary",
    "nanoxpu/evolution_cli.py": "trusted repository evolution command entry",
    "nanoxpu/deployment/evolution.py": "stable repository rollout and recovery coordinator",
    "nanoxpu/campaign.py": "bounded CPU scheduler and provider experiments",
    "nanoxpu/doctor.py": "worker capability preflight",
    "nanoxpu/trial.py": "cold verification and trial provenance",
    "nanoxpu/config.py": "configuration contract",
    "nanoxpu/context.py": "process-local config flags and resource context",
    "nanoxpu/kernel_catalog.py": "deterministic vendor kernel selection and locks",
    "nanoxpu/unit_runtime.py": "dynamic Unit lifecycle and dependency registry",
    "nanoxpu/runtime_identity.py": "runtime provenance",
    "nanoxpu/sampling_params.py": "request value contract",
    "nanoxpu/deployment/__init__.py": "package entry",
    "nanoxpu/deployment/cli.py": "deployment command entry",
    "nanoxpu/deployment/composition.py": "composition root",
    "nanoxpu/deployment/schema.py": "deployment configuration contract",
    "nanoxpu/deployment/supervisor.py": "process supervision and recovery boundary",
    "nanoxpu/kv/__init__.py": "package entry",
    "nanoxpu/server/__init__.py": "package entry",
    "nanoxpu/server/cli.py": "server command entry",
    "nanoxpu/server/config.py": "server configuration contract",
    "nanoxpu/server/runtime.py": "process watchdog and shutdown boundary",
    "nanoxpu/utils/hashing.py": "shared provenance primitive",
}


def scope_plans():
    return {
        **{f"scheduler/{p}": scheduler_profile_plan(p) for p in ("fcfs", "greedy")},
        **{f"worker/{mode}/tp{tp}": cuda_execution_plan(mode == "eager", tp)
           for mode in ("eager", "graph") for tp in (1, 2)},
        "worker/cpu/tp1": cpu_execution_plan(),
        "host": host_plan(),
        "frontend": frontend_plan(),
        "service": service_engine_plan("nanoxpu.server.engine.NanoEngine"),
        "stage/injected": stage_plan("injected.model", "injected.connector"),
        "node": node_plan(),
        **{f"planning/{m}": planning_plan(m) for m in ("colocated", "disaggregated")},
        **{f"control/{m}": control_plan(m) for m in ("colocated", "disaggregated")},
    }


def inventory(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    actual = {p.relative_to(root).as_posix() for p in (root / "nanoxpu").rglob("*.py")}
    owners = {}
    plans = scope_plans()
    incomplete = []
    for scope, plan in plans.items():
        for atom in plan.atoms:
            if not atom.sources or not atom.tests:
                incomplete.append(f"{scope}:{atom.id}")
            for source in atom.sources:
                owners.setdefault(source, set()).add(f"{scope}:{atom.id}")
    declared = set(owners) | set(STABLE_SOURCES)
    return {
        "scope": "source-boundary-audit",
        "plans": sorted(plans),
        "incomplete": sorted(incomplete),
        "source_count": len(actual),
        "atom_owned_count": len(actual & set(owners)),
        "stable_count": len(actual & set(STABLE_SOURCES)),
        "unclassified": sorted(actual - declared),
        "stale": sorted(declared - actual),
        "overlap": sorted(set(owners) & set(STABLE_SOURCES)),
        "atom_owners": {k: sorted(v) for k, v in sorted(owners.items())},
        "stable_sources": STABLE_SOURCES,
    }


def replacement_contract(scope, plan, atom):
    """Single trusted same-interface implementation change, NOT an edit of a shared source."""
    target = resolve((replace(a, impl=a.impl + ".probe") if a == atom else a for a in plan.atoms),
                     plan.capabilities)
    if scope.startswith("worker/"):
        impact = worker_change(plan, target, tp="tp" in plan.capabilities)
    else:
        impact = change_plan(plan, target)
        if scope.startswith("scheduler/") and atom.id in ("prefill", "decode"):
            impact["action"] = "empty_policy_rebind"
        if (scope, atom.id) in {("host", "host_step"), ("frontend", "request_codec")}:
            impact["action"] = "empty_apply"
        if impact["action"] == "cold_restart":
            for state in impact["state_actions"].values():
                state["action"] = "restart"
    return {k: impact[k] for k in ("action", "affected_atoms", "state_actions", "required_tests")}


def contracts(scope=None, unit=None):
    """Resolve builtin contracts without executing factories or inferring live state."""
    manifests = {name: read_unit(name) for name in UNIT_NAMES}
    rows = {}
    for name, plan in scope_plans().items():
        if scope is not None and name != scope:
            continue
        providers = {c: a.id for a in plan.atoms for c in a.provides}
        for atom in plan.atoms:
            if unit is not None and unit != atom.id:
                continue
            matches = [key for key, decl in manifests.items()
                       if decl == atom or (decl.impl.startswith("injected.") and
                                          replace(decl, impl=atom.impl) == atom)]
            if len(matches) != 1 or not atom.sources or not atom.tests:
                raise ValueError(f"{name}:{atom.id} missing unique declaration, sources or tests")
            manifest = f"nanoxpu/units/{matches[0]}.py"
            impact = change_plan(plan, plan, changed_files=atom.sources)
            rows[f"{name}:{atom.id}"] = {
                "scope": name, "plan_identity": plan.identity, "manifest": manifest,
                "definition": asdict(atom), "providers": {c: providers[c] for c in atom.requires},
                "consumers": sorted(a.id for a in plan.atoms if set(a.requires).intersection(atom.provides)),
                "source_impact": impact,
                "registered_replacement": replacement_contract(name, plan, atom),
            }
    if not rows:
        raise ValueError("unknown scope or unit")
    return {"schema_version": 1, "scope": "offline-contracts", "units": rows}
