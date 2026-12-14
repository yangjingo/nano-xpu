"""Run the installed serve command, real SSH, Qwen3, Router and curl in one test."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from uuid import uuid4

import pytest
import yaml

from nanoxpu.deployment.controller import Controller
from nanoxpu.deployment.ledger import DeploymentLedger
from nanoxpu.deployment.node_drain import require_receipt
from nanoxpu.deployment.schema import load_config
from nanoxpu.runtime_identity import runtime_identity
from nanoxpu.utils.hashing import sha256_file
from tests.helpers.process import ROOT, free_port
from tests.integration.test_ssh_controller import ssh_host  # Shared localhost SSH fixture.
from tests.manual.real_cpu import MAX_TOKENS, MESSAGES, MODEL_ID, REVISION, WEIGHTS, validate_stream


def drain_served_worker(name, state, payload):
    controller = Controller.load(name, root=state)
    try:
        worker, = controller.plan.workers
        record, = [r for r in controller.ledger.read()["roles"] if r["spec"]["id"] == worker.id]
        generation, owner = record["generation"], record["owner"]
        tx, seconds = uuid4().hex, float(controller.plan.profile.timeouts.drain_seconds)
        def drain():
            report = controller.rpc(worker, "drain", owner=owner, generation=generation,
                                    transaction=tx, drain_seconds=seconds)
            return require_receipt(report, worker.instance_id, generation, tx, seconds=seconds, owner=owner)
        receipt = drain()
        assert receipt == drain() and receipt["outcome"] == "empty"
        assert controller.get(worker, "/health").status_code == 200
        assert controller.readiness.get(worker, "/ready").status_code == 503
        denied = controller.http.post(worker.url + "/v1/chat/completions", json=payload)
        assert denied.status_code == 503 and denied.json()["error"]["code"] == "engine_not_ready"
        return {key: receipt[key] for key in ("contract", "mode", "outcome", "admitted")}
    finally:
        controller.close()


@pytest.fixture
def runtime_checkout():
    def current_checkout(_):
        identity = runtime_identity()
        assert identity["clean"] and identity["revision"] and Path(identity["source_root"]) == ROOT
        return ROOT, identity["revision"]

    return current_checkout


@pytest.mark.parametrize("entry", ["cli", "yaml"])
def test_qwen_cpu_serve_and_curl(tmp_path, example_files, request, router_binary, entry, monkeypatch):
    model = Path(os.environ["NANO_XPU_REAL_CPU_MODEL"]).resolve()
    acceptance = json.loads(Path(os.environ["NANO_XPU_REAL_CPU_REPORT"]).read_text(encoding="utf-8"))
    assert (acceptance["model_id"], acceptance["revision"], acceptance["weights_sha256"]) == (MODEL_ID, REVISION, WEIGHTS)
    assert sha256_file(model / "model.safetensors") == WEIGHTS
    nano_xpu = shutil.which("nano-xpu")
    assert nano_xpu, "install the nano-xpu console command"

    ports = set()
    while len(ports) < 3:
        ports.add(free_port())
    http_port, dist_port, router_port = sorted(ports)
    if entry == "cli":
        name = served_model_name = "qwen-cpu"
        state = tmp_path / "controller-state"
        monkeypatch.setenv("NANO_XPU_STATE_DIR", str(tmp_path / "node-state"))
        launch = [str(model), "--device", "cpu", "--port", str(router_port),
                  "--worker-port", str(http_port), "--distributed-port", str(dist_port)]
    else:
        cluster, profile = load_config(example_files / "deployment" / "cluster-cpu.yaml")
        name, served_model_name = cluster.name, profile.served_model_name
        worker, = cluster.workers
        worker = worker.model_copy(update={"http_port": http_port, "distributed_port": dist_port})
        cluster = cluster.model_copy(update={"workers": [worker]})
        ssh_root, _, ssh_profile = request.getfixturevalue("ssh_host")
        profile = profile.model_copy(update={
            "model_path": str(model), "ssh": ssh_profile.ssh,
            "runtime": ssh_profile.runtime.model_copy(update={"nano_xpu_bin": nano_xpu,
                "expected_packages": {"torch": "2.7.1+cpu", "transformers": "4.57.6"}}),
            "engine": profile.engine.model_copy(update={"track_trial": True}),
            "router": profile.router.model_copy(update={"executable": str(router_binary), "port": router_port}),
        })
        config_path = ssh_root / "cluster-cpu.yaml"
        config_path.write_text(yaml.safe_dump(cluster.model_dump(mode="json")), encoding="utf-8")
        (ssh_root / cluster.profile).write_text(yaml.safe_dump(profile.model_dump(mode="json")), encoding="utf-8")
        state = ssh_root / "controller-state"
        launch = ["-f", str(config_path)]

    def cli(*args, check=True):
        command = [nano_xpu, "serve", *args]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=150)
        if check:
            assert result.returncode == 0, result.stderr
        return result

    def management(action, **kwargs):
        return cli(action, "--name", name, "--state-dir", str(state), **kwargs)

    planned = json.loads(cli("plan", *launch).stdout)
    assert not planned["unresolved"]
    assert planned["router_url"] == f"http://127.0.0.1:{router_port}"
    stop = None
    try:
        started = json.loads(cli(*launch, "--detach", "--state-dir", str(state)).stdout)
        assert started["ready"] and started["phase"] == "RUNNING"
        assert started["router_url"] == planned["router_url"]
        assert {item["role"] for item in started["roles"] if item["ready"]} == {"colocated", "router"}
        status = json.loads(management("status").stdout)
        assert status["ready"] and status["phase"] == "RUNNING"

        payload = {"model": served_model_name, "messages": MESSAGES,
                   "temperature": 0, "max_tokens": MAX_TOKENS}

        def curl(*, stream):
            response = subprocess.run(
                ["curl", "--noproxy", "*", "--fail-with-body", "--silent", "--show-error",
                 "--no-buffer", "--connect-timeout", "5", "--max-time", "60",
                 "-H", "Content-Type: application/json", "--write-out", "\\n%{http_code} %{content_type}",
                 "--data-binary", json.dumps({**payload, "stream": stream}),
                 started["router_url"] + "/v1/chat/completions"],
                capture_output=True, text=True, timeout=70,
            )
            assert response.returncode == 0, f"{response.stderr}\n{response.stdout}"
            body, headers = response.stdout.rsplit("\n", 1)
            assert headers.split(";")[0] == ("200 text/event-stream" if stream else "200 application/json")
            return body

        output = json.loads(curl(stream=False))
        assert output["model"] == served_model_name
        assert output["choices"][0]["message"]["content"] == acceptance["http"]
        assert output["usage"]["completion_tokens"] == len(acceptance["hf_token_ids"][2])
        frames = [line[5:].lstrip() for line in curl(stream=True).splitlines() if line.startswith("data:")]
        streamed = validate_stream(frames, acceptance["http"])
        assert streamed["finish_reason"] == output["choices"][0]["finish_reason"]
        drain = drain_served_worker(name, state, payload)
    finally:
        if DeploymentLedger(name, state).path.is_file():
            try:
                logs = management("logs", check=False)
                if logs.returncode == 0:
                    for role, content in json.loads(logs.stdout).items():
                        (tmp_path / f"real-serve-{role}.log").write_text(content, encoding="utf-8")
            finally:
                stop = management("down", check=False)
    assert stop is not None and stop.returncode == 0, stop.stderr if stop is not None else "missing deployment ledger"
    stopped = json.loads(stop.stdout)
    assert stopped["phase"] == "STOPPED" and not stopped["ready"]
    assert all(role["phase"] == "STOPPED" for role in stopped["roles"])
    assert json.loads(management("status").stdout)["phase"] == "STOPPED"
    for port in (http_port, router_port):
        with socket.socket() as connection:
            connection.settimeout(1)
            assert connection.connect_ex(("127.0.0.1", port)) != 0
    evidence = {"entry": entry, "git_revision": runtime_identity()["revision"], "model_id": acceptance["model_id"],
                "model_revision": REVISION,
                "weights_sha256": WEIGHTS, "startup": started, "status": status, "curl_response": output,
                "curl_stream": {**streamed, "done": True}, "drain": drain, "shutdown": stopped, "ports_closed": True}
    (tmp_path / "real-serve-report.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
