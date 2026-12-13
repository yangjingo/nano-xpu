"""Trusted SSH helper to local admission owner. No credential or provider transfer."""
from pathlib import Path
import time

from nanoxpu.deployment.state import durable_json, file_lock, read_json, safe_name
from nanoxpu.deployment.supervisor import role_directory


def mailbox(root, instance, generation):
    return Path(root) / "drains" / safe_name(instance) / safe_name(generation)


def require_receipt(report, instance, generation, transaction):
    if (not isinstance(report, dict) or report.get("contract") != "frontend.drain@1"
            or report.get("instance") != instance or report.get("generation") != generation
            or report.get("transaction") != transaction or report.get("units") != ["*"]
            or report.get("mode") != "wait" or report.get("outcome") not in ("empty", "finished")
            or not report.get("drain_id")):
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
        if prior and prior["transaction"] != txid:
            raise RuntimeError("generation already draining for another transaction")
        if not prior:
            durable_json(command, {"transaction": txid, "seconds": request.drain_seconds,
                                   "owner": request.owner, "generation": request.generation})
        deadline = time.monotonic() + request.drain_seconds + 2
        while time.monotonic() < deadline:
            report = read_json(path / "ack.json")
            if report is not None:
                return require_receipt(report, check(), request.generation, txid)
            time.sleep(0.05)
        raise TimeoutError("worker drain unconfirmed; retain generation")
