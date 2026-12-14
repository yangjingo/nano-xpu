"""Trusted SSH helper to local admission owner. No credential or provider transfer."""
from pathlib import Path
import re
import time

from nanoxpu.deployment.state import durable_json, file_lock, read_json, safe_name
from nanoxpu.deployment.supervisor import role_directory


def mailbox(root, instance, generation):
    return Path(root) / "drains" / safe_name(instance) / safe_name(generation)


def require_receipt(report, instance, generation, transaction, *, seconds, owner=None):
    if (not isinstance(report, dict) or report.get("contract") != "frontend.drain@1"
            or report.get("instance") != instance or report.get("generation") != generation
            or report.get("transaction") != transaction or report.get("units") != ["*"]
            or report.get("mode") != "wait" or report.get("outcome") not in ("empty", "finished")
            or not isinstance(report.get("drain_id"), str) or not re.fullmatch("[a-f0-9]{32}", report["drain_id"])
            or type(report.get("admitted")) is not int or report["admitted"] != int(report["outcome"] == "finished")
            or type(report.get("seconds")) not in (int, float) or report["seconds"] != seconds
            or (owner is not None and report.get("owner") != owner)):
        raise RuntimeError("missing or mismatched worker drain proof")
    return report


def drain_worker(request, root, *, status):
    role = role_directory(request.name, request.role_id, root)
    with file_lock(role / "stop.lock"):
        def check():
            record = status(request, root)
            if (record.get("phase") != "RUNNING" or record.get("owner") != request.owner
                    or record.get("generation") != request.generation
                    or record["spec"]["role"] != "colocated"):
                raise RuntimeError("drain requires recorded running colocated owner")
            return record["spec"]["instance_id"]
        instance = check()
        path = mailbox(root, instance, request.generation)
        txid = safe_name(request.transaction)
        command = path / "command.json"
        prior = read_json(command)
        if prior and (prior["transaction"] != txid or prior["generation"] != request.generation
                      or prior["owner"] != request.owner or prior["seconds"] != request.drain_seconds):
            raise RuntimeError("generation already draining for another transaction or owner")
        if not prior:
            durable_json(command, {"transaction": txid, "seconds": request.drain_seconds,
                                   "owner": request.owner, "generation": request.generation})
        deadline = time.monotonic() + request.drain_seconds + 2
        while time.monotonic() < deadline:
            report = read_json(path / "ack.json")
            if report is not None:
                require_receipt(report, check(), request.generation, txid, seconds=request.drain_seconds)
                return {**report, "owner": request.owner}
            time.sleep(0.05)
        raise TimeoutError("worker drain unconfirmed; retain generation")
