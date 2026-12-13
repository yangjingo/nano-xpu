"""Public configuration-driven CLI; model imports stay inside the worker entry point."""
import argparse
import json
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:2] == ["inspect", "change"]:
        from nanoxpu.change_journal import ChangeJournal
        parser = argparse.ArgumentParser(prog="nano-xpu inspect change")
        parser.add_argument("instance")
        args = parser.parse_args(argv[2:])
        journal = ChangeJournal.for_instance(args.instance)
        record = journal.read()
        print(json.dumps({"record": record, "recovery_identity": journal.recovery_target()}, sort_keys=True))
        return
    if argv[:2] == ["inspect", "contracts"]:
        from nanoxpu.atom_inventory import contracts
        parser = argparse.ArgumentParser(prog="nano-xpu inspect contracts")
        parser.add_argument("--scope")
        parser.add_argument("--unit")
        args = parser.parse_args(argv[2:])
        try:
            print(json.dumps(contracts(args.scope, args.unit), sort_keys=True))
        except ValueError as exc:
            parser.error(str(exc))
        return
    if argv == ["inspect", "inventory"]:
        from nanoxpu.atom_inventory import inventory
        report = inventory()
        print(json.dumps(report, sort_keys=True))
        if report["unclassified"] or report["stale"] or report["overlap"] or report["incomplete"]:
            raise SystemExit(1)
        return
    if argv == ["inspect", "atoms"]:
        from nanoxpu.atom_catalog import scheduler_plan, cpu_execution_plan, cuda_platform_plan, cuda_execution_plan, host_plan, control_plan, frontend_plan, scheduler_profile_plan, planning_plan, node_plan
        from nanoxpu.runtime_identity import runtime_identity
        plan = scheduler_plan()
        print(json.dumps({"scope": "builtin-scheduler", "plan": plan.public_dict(),
                          "plan_identity": plan.identity,
                          "scheduler_profiles": {name: scheduler_profile_plan(name).public_dict() for name in ("fcfs", "greedy")},
                          "platform_plan": cuda_platform_plan().public_dict(),
                          "platform_plan_identity": cuda_platform_plan().identity,
                          "execution_plan": cuda_execution_plan().public_dict(),
                          "execution_plan_identity": cuda_execution_plan().identity,
                          "graph_execution_plan": cuda_execution_plan(False).public_dict(),
                          "graph_execution_plan_identity": cuda_execution_plan(False).identity,
                          "cpu_execution_plan": cpu_execution_plan().public_dict(),
                          "tp_execution_plan": cuda_execution_plan(True, 2).public_dict(),
                          "host_plan": host_plan().public_dict(),
                          "host_plan_identity": host_plan().identity,
                          "frontend_plan": frontend_plan().public_dict(),
                          "node_plan": node_plan().public_dict(),
                          "planning_plans": {mode: planning_plan(mode).public_dict() for mode in ("colocated", "disaggregated")},
                          "control_plans": {mode: control_plan(mode).public_dict() for mode in ("colocated", "disaggregated")},
                          "runtime": runtime_identity()}, sort_keys=True))
        return
    if argv[:2] == ["inspect", "manifest"]:
        from nanoxpu.atom_manifest import read_manifest
        from nanoxpu.atoms import change_plan
        parser = argparse.ArgumentParser(prog="nano-xpu inspect manifest")
        parser.add_argument("path")
        parser.add_argument("--base")
        parser.add_argument("--changed-file", action="append", default=[])
        args = parser.parse_args(argv[2:])
        try:
            plan = read_manifest(args.path)
            report = {"scope": "offline-manifest", "plan": plan.public_dict(), "plan_identity": plan.identity}
            if args.base:
                report["change"] = change_plan(read_manifest(args.base), plan, changed_files=args.changed_file)
            elif args.changed_file:
                parser.error("--changed-file requires --base")
        except (OSError, ValueError, TypeError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, sort_keys=True))
        return
    if argv == ["runtime-info"]:
        from nanoxpu.runtime_identity import runtime_identity
        print(json.dumps(runtime_identity(), sort_keys=True))
        return
    if argv and argv[0] == "_worker":
        from nanoxpu.server.cli import main as worker_main
        return worker_main(argv[1:])
    if argv and argv[0] == "generate":
        from nanoxpu.generate_cli import main as generate_main
        return generate_main(argv[1:])
    if argv and argv[0] == "evolve":
        from nanoxpu.evolution_cli import main as evolve_main
        return evolve_main(argv[1:])
    if argv and argv[0] == "serve":
        try:
            from nanoxpu.deployment.cli import main as serve_main
        except ImportError as exc:
            raise SystemExit("Serving control dependencies are missing; install nano-xpu[deploy].") from exc
        return serve_main(argv[1:])
    parser = argparse.ArgumentParser(prog="nano-xpu")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Probe device libraries and run a tensor operation per rank")
    doctor.add_argument("--device", choices=("cpu", "cuda"), required=True)
    doctor.add_argument("--tp", type=int, default=1)
    doctor.add_argument("--graph", action="store_true")
    commands.add_parser("generate", help="Generate locally with the Nano-XPU engine")
    commands.add_parser("evolve", help="Stage, verify and activate repository versions")
    commands.add_parser("serve", help="Start MODEL --device cpu or -f cluster.yaml, or plan/status/logs/down")
    inspect = commands.add_parser("inspect", help="Inspect implemented atom contracts")
    sub = inspect.add_subparsers(dest="inspect_command", required=True)
    sub.add_parser("atoms")
    sub.add_parser("contracts", help="Inspect offline Unit dependencies, sources and required tests")
    sub.add_parser("change", help="Read the durable decision and restart target for an instance")
    sub.add_parser("inventory", help="Audit atom-owned and stable framework source boundaries")
    sub.add_parser("manifest", help="Validate or compare a JSON atom plan without importing providers")
    commands.add_parser("runtime-info", help="Report actual imported package provenance without loading a model")
    if argv and argv[0] == "deploy":
        parser.error("deploy was removed: use nano-xpu serve -f CONFIG to start, or nano-xpu serve plan/status/logs/down")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        from nanoxpu.doctor import probe
        report = probe(args.device, args.tp, args.graph)
        print(json.dumps(report, sort_keys=True))
        if not report["ready"]:
            raise SystemExit(1)
