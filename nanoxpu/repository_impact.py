"""Conservative cross-scope source impact. Never import candidate modules here."""
import ast
from pathlib import Path
from importlib.util import resolve_name

from nanoxpu.atom_inventory import STABLE_SOURCES, scope_plans
from nanoxpu.atoms import change_plan
from nanoxpu.repository_snapshot import compare_snapshots


def import_graph(root):
    root = Path(root)
    modules = {}
    for path in (root / "nanoxpu").rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        name = rel[:-3].replace("/", ".")
        modules[name.removesuffix(".__init__")] = rel
    reverse = {}
    opaque = set()
    for name, rel in modules.items():
        package = name if rel.endswith("/__init__.py") else name.rpartition(".")[0]
        syntax = ast.parse((root / rel).read_bytes(), filename=rel)
        imports = set()
        for node in ast.walk(syntax):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                target = node.module or ""
                if node.level:
                    try:
                        target = resolve_name("." * node.level + target, package)
                    except ImportError:
                        opaque.add(rel)
                        continue
                imports.add(target)
                imports.update(target + "." + alias.name for alias in node.names if alias.name != "*")
            elif isinstance(node, ast.Call):
                fn = node.func
                if (isinstance(fn, ast.Name) and fn.id in ("__import__", "exec", "eval")
                    or isinstance(fn, ast.Attribute) and fn.attr in ("import_module", "exec_module")):
                    opaque.add(rel)
        for imported in imports:
            parts = imported.split(".")
            for i in range(1, len(parts) + 1):
                dependency = modules.get(".".join(parts[:i]))
                if dependency and dependency != rel:
                    reverse.setdefault(dependency, set()).add(rel)
    return reverse, opaque


def repository_impact(base, candidate, plans=None):
    report = compare_snapshots(base, candidate)
    changed = set(report["changed_files"])
    runtime = {p for p in changed if p.startswith("nanoxpu/")}
    config = {p for p in changed if p in ("pyproject.toml", "setup.py", "setup.cfg")
              or p.startswith(("vendor/", "scripts/", ".github/ci/", ".github/workflows/"))
              or p.endswith((".so", ".cu", ".cpp", ".c", ".h", ".hpp", ".toml", ".lock"))}
    impacted = set(runtime)
    for root in (base, candidate):
        reverse, opaque = import_graph(root)
        if runtime:
            impacted.update(opaque)
        # Reverse closure includes deleted files and changed import edges.
        while True:
            closure = impacted | {consumer for dep in impacted for consumer in reverse.get(dep, ())}
            if closure == impacted:
                break
            impacted = closure
    # Edges may alternate between old and new graphs: converge across both.
    graphs = [import_graph(root)[0] for root in (base, candidate)]
    while True:
        closure = impacted | {consumer for graph in graphs for dep in impacted for consumer in graph.get(dep, ())}
        if closure == impacted:
            break
        impacted = closure
    plans = scope_plans() if plans is None else plans
    owners = {p for plan in plans.values() for atom in plan.atoms for p in atom.sources}
    unknown = impacted - owners - STABLE_SOURCES.keys()
    framework = impacted & STABLE_SOURCES.keys()
    full = bool(config or unknown or framework)
    scopes = {}
    for scope, plan in plans.items():
        relevant = sorted(impacted & {p for atom in plan.atoms for p in atom.sources})
        if full or relevant:
            scopes[scope] = change_plan(plan, plan, environment_changed=full, changed_files=relevant)
    # Whole-repository code changes always execute in a fresh interpreter.
    # The report is an impact estimate, not permission for in-process reload.
    return {**report, "impacted_sources": sorted(impacted),
            "framework_sources": sorted(framework), "build_inputs": sorted(config),
            "unknown_sources": sorted(unknown), "scopes": scopes,
            "action": "restart_repository" if changed else "no_change"}
