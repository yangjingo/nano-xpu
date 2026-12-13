"""Translate local CPU flags or a cluster file into the same deployment lifecycle."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import httpx

from nanoxpu.deployment.planner import plan, plan_file
from nanoxpu.deployment.controller import Controller
from nanoxpu.deployment.schema import ClusterConfig, RuntimeProfile, ROUTER_REVISION
from nanoxpu.runtime_identity import runtime_identity


def local_runtime(model, router_bin):
    root = Path(model).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"model directory not found: {root}")
    if sys.platform != "linux":
        raise ValueError("local serve requires Linux and the pinned vllm-router")
    identity = runtime_identity()
    if not identity["clean"] or not identity["revision"]:
        raise ValueError("local CPU serve requires a clean Git checkout installed with pip install -e .")
    router = router_bin or os.getenv("NANO_XPU_ROUTER_BIN") or "vllm-router"
    router = shutil.which(os.path.expanduser(router))
    cli = shutil.which("nano-xpu")
    if not cli or not router:
        raise ValueError("install nano-xpu and specify --router-bin or put the pinned vllm-router on PATH")
    return str(root), os.path.abspath(router), {
        "nano_xpu_bin": os.path.abspath(cli), "workdir": identity["source_root"],
        "expected_nano_xpu_revision": identity["revision"], "helper_python": sys.executable}


def local_plan(args):
    root, router, runtime = local_runtime(args.model, args.router_bin)
    loopback = "127.0.0.1"
    cluster = ClusterConfig(
        schema_version=1, name="qwen-cpu" if args.name is None else args.name, mode="colocated",
        profile="local", router={"ip": loopback}, workers=[{
            "id": "worker", "ip": loopback, "role": "colocated", "gpus": [],
            "http_port": args.worker_port, "distributed_port": args.distributed_port}],
    )
    profile = RuntimeProfile(
        schema_version=1, model_path=str(root), ssh="local",
        served_model_name=args.served_model_name if args.served_model_name is not None else cluster.name,
        runtime=runtime,
        router={"executable": router, "source_revision": ROUTER_REVISION,
                "port": 8000 if args.port is None else args.port},
        engine={"device": "cpu", "max_model_len": 512, "max_num_batched_tokens": 128, "cpu_kv_blocks": 8},
        kv={"expected_version": "unused-in-colocated-mode"},
    )
    return plan(cluster, profile)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="nano-xpu serve",
        description="Start a local CPU model or a cluster from YAML. Both use the managed Router.",
        usage="%(prog)s [plan] (MODEL --device cpu | -f CONFIG) [options] | %(prog)s {status,logs,down} --name NAME",
        allow_abbrev=False,
    )
    parser.add_argument("model", nargs="?", metavar="MODEL", help="Local model directory (Linux CPU)")
    parser.add_argument("-f", "--file", help="Cluster YAML")
    parser.add_argument("--detach", action="store_true", help="Start in background after readiness")
    parser.add_argument("--name", help="Deployment name (local default: qwen-cpu)")
    parser.add_argument("--state-dir", help="Ledger directory for start/status/logs/down")
    parser.add_argument("--role", help="Filter logs by role type or worker ID")
    local = parser.add_argument_group("Local CPU only (no YAML or SSH)")
    local.add_argument("--device", choices=["cpu"], help="Required with MODEL")
    local.add_argument("--router-bin", help="Pinned Router binary (NANO_XPU_ROUTER_BIN or vllm-router on PATH)")
    local.add_argument("--served-model-name", help="HTTP model alias (defaults to deployment name)")
    local.add_argument("--port", type=int, help="Router port (8000)")
    local.add_argument("--worker-port", type=int, help="Worker port (8100)")
    local.add_argument("--distributed-port", type=int, help="Rendezvous port (23000)")
    argv = sys.argv[1:] if argv is None else argv
    command = argv[0] if argv and argv[0] in ("plan", "status", "logs", "down") else "up"
    if command != "up":
        argv = argv[1:]
    elif argv and argv[0] == "up":
        parser.error("omit 'up' to start")
    args = parser.parse_args(argv)
    if args.model is None and any(value is not None for value in (
            args.device, args.router_bin, args.served_model_name, args.port, args.worker_port, args.distributed_port)):
        parser.error("local options require MODEL and cannot override YAML or management commands")
    if command in ("up", "plan"):
        if (args.file is not None and args.model is not None) or (not args.file and not (args.model and args.device)):
            parser.error("use nano-xpu serve -f CONFIG or nano-xpu serve MODEL --device cpu")
        if (args.name is not None and args.file) or args.role:
            parser.error("--name requires local mode; --role requires logs")
        if command == "plan" and (args.detach or args.state_dir):
            parser.error("plan does not accept --detach or --state-dir")
    else:
        if not args.name:
            parser.error("--name is required for status/logs/down")
        if args.model is not None or args.file or args.detach or (args.role and command != "logs"):
            parser.error("management commands do not accept MODEL/-f/--detach; --role is only valid for logs")
    controller = None
    try:
        if command in ("plan", "up"):
            deployment = plan_file(args.file) if args.file else local_plan(args)
            if command == "plan":
                result = deployment.public_dict()
            else:
                controller = Controller(deployment, root=args.state_dir)
                result = controller.up()
        else:
            controller = Controller.load(args.name, root=args.state_dir)
            result = controller.logs(args.role) if command == "logs" else getattr(controller, command)()
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        if command == "status" and result["phase"] not in ("RUNNING", "STOPPED"):
            raise SystemExit(1)
        if command == "up" and not args.detach:
            try:
                while True:
                    time.sleep(1)
                    status = controller.status()
                    if not status["ready"]:
                        controller.down()
                        raise RuntimeError("cluster became degraded; recorded roles stopped")
            except KeyboardInterrupt:
                print(json.dumps(controller.down(), indent=2), flush=True)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        if command == "plan":
            parser.error(str(exc))
        parser.exit(1, f"deployment failed: {exc}\n")
    except (RuntimeError, httpx.HTTPError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"deployment failed: {exc}\n")
    finally:
        if controller is not None:
            controller.close()
