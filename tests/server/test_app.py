from tests.helpers.http import payload, client_for
import asyncio
import importlib.metadata
import os
import socket
import shutil
import subprocess
import sys
import threading
import time

import httpx
import pytest

from nanoxpu.server.cli import parse_config
from nanoxpu.server.app import create_app
from nanoxpu.server.config import ServerConfig
from tests.helpers.support import TestEngine






def test_imports_and_worker_help_do_not_load_cuda():
    result = subprocess.run([sys.executable, "-c", "import nanoxpu, nanoxpu.server.app, sys; assert not any(x in sys.modules for x in ('torch', 'transformers', 'triton', 'flash_attn')); from nanoxpu.cli import main; main(['_worker', '--help'])"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--tensor-parallel-size" in result.stdout
    assert "--max-num-batched-tokens" in result.stdout


def test_console_entry_point():
    entry = next(ep for ep in importlib.metadata.distribution("nano-xpu").entry_points if ep.name == "nano-xpu")
    assert entry.value == "nanoxpu.cli:main"
    assert entry.load().__name__ == "main"


@pytest.mark.parametrize("flag,value", [
    ("--tensor-parallel-size", "0"), ("--tensor-parallel-size", "9"),
    ("--max-num-batched-tokens", "0"), ("--max-num-seqs", "-1"),
    ("--max-model-len", "0"), ("--gpu-memory-utilization", "nan"),
    ("--gpu-memory-utilization", "1"), ("--port", "0"), ("--distributed-port", "65536"),
])
def test_cli_rejects_invalid_configuration(tmp_path, flag, value):
    with pytest.raises(SystemExit) as exc:
        parse_config([str(tmp_path), flag, value])
    assert exc.value.code == 2


def test_cli_missing_model(tmp_path):
    with pytest.raises(SystemExit):
        parse_config([str(tmp_path / "missing")])


def test_cli_rejects_empty_model_alias(tmp_path):
    with pytest.raises(SystemExit):
        parse_config([str(tmp_path), "--served-model-name", ""])


def test_split_configuration_is_forwarded(tmp_path):
    config = parse_config([str(tmp_path), "--tensor-parallel-size", "2", "--max-num-batched-tokens", "128", "--max-num-seqs", "16", "--distributed-port", "2345"])
    async def scenario():
        engine = TestEngine(config)
        app = create_app(config, lambda config_seen: engine if config_seen == config else None)
        async with app.router.lifespan_context(app):
            assert engine.config.tensor_parallel_size == 2
            assert engine.config.max_num_batched_tokens == 128
            assert engine.config.max_num_seqs == 16
            assert engine.config.distributed_port == 2345
    asyncio.run(scenario())


def test_routes_and_lifecycle(tmp_path):
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/ready")).status_code == 200
            assert (await client.get("/v1/models")).json()["data"][0]["id"] == "qwen-test"
            for _ in range(100):
                response = await client.post("/v1/chat/completions", json=payload())
                assert response.status_code == 200
                result = response.json()
                assert result["object"] == "chat.completion"
                assert result["choices"][0]["message"]["role"] == "assistant"
                assert result["usage"] == {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
            assert app.state.service.active is None
        assert engine.closed == 1
        assert len({thread for _, thread in engine.calls}) == 1
        assert engine.calls[0][1] != threading.get_ident()
    asyncio.run(scenario())


@pytest.mark.parametrize("changes", [
    {"messages": []}, {"messages": [{"role": "user", "content": ["image"]}]},
    {"temperature": -0.1}, {"temperature": "0.6"}, {"temperature": True},
    {"stream": True}, {"stream": "false"}, {"n": 2}, {"n": True},
    {"max_tokens": 0}, {"max_tokens": True}, {"max_tokens": "8"},
    {"stop": ["end"]}, {"tools": []},
])
def test_request_validation(tmp_path, changes):
    async def scenario():
        async with client_for(tmp_path) as (client, _, engine):
            response = await client.post("/v1/chat/completions", json=payload(**changes))
            assert response.status_code == 400, response.text
            assert response.json()["error"]["code"] == "invalid_request"
            assert not engine.started.is_set()
            assert (await client.post("/v1/chat/completions", json=payload())).status_code == 200
    asyncio.run(scenario())


def test_wrong_model_and_capacity_error_are_recoverable(tmp_path):
    async def scenario():
        async with client_for(tmp_path) as (client, _, _engine):
            assert (await client.post("/v1/chat/completions", json=payload(model="unknown"))).status_code == 404
            assert (await client.post("/v1/chat/completions", json=payload(max_tokens=4096))).status_code == 400
            assert (await client.post("/v1/chat/completions", json=payload())).status_code == 200
    asyncio.run(scenario())


def test_not_ready():
    # ASGITransport without lifespan intentionally simulates pre-startup state.
    async def scenario():
        app = create_app(ServerConfig("."), TestEngine)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for method, route in (("GET", "/ready"), ("GET", "/v1/models"), ("POST", "/v1/chat/completions")):
                response = await client.request(method, route, json=payload() if method == "POST" else None)
                assert response.status_code == 503
        await app.state.service.close()
    asyncio.run(scenario())


def test_busy_and_cancelled_connection_keep_slot_until_engine_finishes(tmp_path):
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            engine.release.clear()
            first = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
            assert await asyncio.to_thread(engine.started.wait, 2)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            try:
                response = await client.post("/v1/chat/completions", json=payload())
                assert response.status_code == 429
                assert response.headers["Retry-After"] == "1"
                assert (await asyncio.wait_for(client.get("/health"), 1)).status_code == 200
                assert (await client.get("/ready")).status_code == 200
            finally:
                engine.release.set()
            await asyncio.wait_for(asyncio.shield(app.state.service.active), 2)
            await asyncio.sleep(0)
            assert (await client.post("/v1/chat/completions", json=payload())).status_code == 200
    asyncio.run(scenario())


def test_start_failure_is_closed(tmp_path):
    engine = TestEngine(ServerConfig(str(tmp_path)))
    engine.fail_start = True
    async def scenario():
        app = create_app(engine.config, lambda _: engine)
        with pytest.raises(RuntimeError, match="startup failure"):
            async with app.router.lifespan_context(app):
                pytest.fail("startup unexpectedly succeeded")
        assert engine.closed == 1
        assert not app.state.service.ready
    asyncio.run(scenario())


def test_fatal_generation_marks_unhealthy(tmp_path):
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            notifications = []
            app.state.on_fatal = lambda: notifications.append("failed")
            engine.fail_generation = True
            response = await client.post("/v1/chat/completions", json=payload())
            assert response.status_code == 500
            assert "injected generation failure" not in response.text
            assert (await client.get("/health")).status_code == 503
            assert (await client.get("/ready")).status_code == 503
            assert (await client.post("/v1/chat/completions", json=payload())).status_code == 503
            assert notifications == ["failed"]
    asyncio.run(scenario())


def test_real_http_subprocess_and_same_port_restart(tmp_path, example_files):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    log_path = tmp_path / "cpu-server.log"
    for iteration in range(2):
        with log_path.open("a", encoding="utf-8") as log:
            command = [
                sys.executable, "-m", "tests.helpers.cpu_server", "_worker", str(tmp_path),
                "--port", str(port), "--served-model-name", "qwen3-0.6b",
            ]
            powershell = shutil.which("pwsh") if sys.platform == "win32" else None
            if powershell and iteration == 0:
                command = [powershell, "-NoProfile", "-File", str(example_files / "serve/serve-cpu.ps1"),
                           "-Python", sys.executable, "-Port", str(port)]
            process = subprocess.Popen(command, stdout=log, stderr=log, creationflags=flags)
            try:
                deadline = time.monotonic() + 15
                with httpx.Client(base_url=url, timeout=2) as client:
                    while True:
                        assert process.poll() is None, log_path.read_text(encoding="utf-8")
                        try:
                            if client.get("/ready").status_code == 200:
                                break
                        except httpx.TransportError:
                            pass
                        assert time.monotonic() < deadline, log_path.read_text(encoding="utf-8")
                        time.sleep(0.1)
                    # Exercise the supplied request script's embedded Python over a real socket.
                    script = (example_files / "serve/request-qwen.sh").read_text(encoding="utf-8")
                    source = script.split("python - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
                    env = {**os.environ, "BASE_URL": url, "SERVED_MODEL_NAME": "qwen3-0.6b"}
                    call = subprocess.run([sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=10)
                    assert call.returncode == 0, call.stderr
                    assert "CPU TEST ENGINE" in call.stdout
                    if powershell and iteration == 0:
                        call = subprocess.run([
                            powershell, "-NoProfile", "-File", str(example_files / "serve/request-cpu.ps1"),
                            "-BaseUrl", url, "-Shutdown",
                        ], capture_output=True, text=True, timeout=10)
                        assert call.returncode == 0, call.stderr
                        assert "CPU TEST ENGINE" in call.stdout
                    else:
                        assert client.post("/__test__/shutdown").status_code == 200
                assert process.wait(timeout=10) == 0, log_path.read_text(encoding="utf-8")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=5)


def test_shutdown_watchdog_bounds_stuck_process():
    source = """
import time
from nanoxpu.server.app import create_app
from nanoxpu.server.config import ServerConfig
from nanoxpu.server.runtime import ManagedServer
from tests.helpers.support import TestEngine
config = ServerConfig('.')
server = ManagedServer(create_app(config, TestEngine), config, shutdown_timeout=0.1)
server.request_shutdown()
time.sleep(10)
"""
    result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, timeout=5)
    assert result.returncode == 1
    assert "shutdown timed out" in result.stderr


def test_frontend_and_owner_thread_engine_have_actual_atom_snapshots(tmp_path):
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            report = await app.state.service.runtime_snapshot()
            assert {a["status"] for a in report["frontend"]["atoms"]} == {"ACTIVE"}
            assert {a["status"] for a in report["engine"]["atoms"]} == {"ACTIVE"}
            assert report["engine"]["load_order"] == ("service_engine", "service_capabilities")
            assert report["engine"]["registry_epoch"] == 1
            assert app.state.service.engine is engine
            assert (await client.post("/v1/chat/completions", json=payload())).status_code == 200
        assert app.state.service.frontend_atoms.closed
        assert engine.closed == 1
    asyncio.run(scenario())


def test_frontend_belongs_to_lifespan_thread_not_app_constructor(tmp_path):
    # Like the real P/D router fixture, construct on one thread and serve on another.
    cfg = ServerConfig(str(tmp_path), served_model_name="qwen-test")
    engine = TestEngine(cfg)
    app = create_app(cfg, lambda _: engine)
    service = app.state.service
    creator = threading.get_ident()
    assert not service.ready and not engine.calls

    async def serve():
        owner = threading.get_ident()
        assert owner != creator
        async with app.router.lifespan_context(app):
            assert service.frontend_atoms.owner == owner
            assert service.ready and service.codec_ref.get() is service.codec
            with pytest.raises(RuntimeError, match="owner thread"):
                await service.run(service.codec_ref.get)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                assert (await client.post("/v1/chat/completions", json=payload())).status_code == 200
        assert service.frontend_atoms.closed and not service.ready
        assert [method for method, _ in engine.calls] == ["start", "complete", "close"]
        assert len({tid for _, tid in engine.calls} | {owner, creator}) == 3

    asyncio.run(asyncio.to_thread(asyncio.run, serve()))


def test_service_change_closes_admission_and_waits_for_owner_thread(tmp_path):
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            service = app.state.service
            calls = []
            def apply(target, *, base_identity, verify):
                calls.append((target, base_identity, threading.get_ident()))
                assert not service.ready
                assert verify({})
                return {"action": "empty_apply"}
            engine.apply_worker_atoms = apply
            engine.apply_healthy = lambda: True
            report = await service.apply_worker_atoms("candidate", base_identity="old", verify=lambda _: True)
            assert report["action"] == "empty_apply" and service.ready
            assert calls[0][2] == engine.calls[0][1]
            assert (await client.post("/v1/chat/completions", json=payload())).status_code == 200
    asyncio.run(scenario())


def test_frontend_codec_apply_reaches_actual_http_response_and_retains_gate(tmp_path):
    from dataclasses import replace
    from nanoxpu.atoms import Bound, resolve
    from nanoxpu.atom_registry import Provider
    from nanoxpu.atom_catalog import frontend_plan
    from nanoxpu.server.codec import RequestCodec
    class Alternate(RequestCodec):
        def response(self, result):
            response = super().response(result)
            response["object"] = "chat.completion"
            response["provider_test"] = True
            return response

    async def scenario():
        cfg = ServerConfig(str(tmp_path), served_model_name="qwen-test")
        engine = TestEngine(cfg)
        base = frontend_plan()
        replacement = replace(next(a for a in base.atoms if a.id == "request_codec"), impl="test.alternate_codec")
        target = resolve(tuple(replacement if a.id == replacement.id else a for a in base.atoms))
        app = create_app(cfg, lambda _: engine,
                         frontend_providers=(Provider(replacement, lambda _: Bound(Alternate(cfg))),))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                service = app.state.service
                gate, executor = service.gate, service.executor
                original = service.codec_ref
                with pytest.raises(ValueError, match="verification failed"):
                    await service.apply_frontend_atoms(target, base_identity=base.identity, verify=lambda _: False)
                with pytest.raises(RuntimeError, match="stale service reference"):
                    original.get()
                assert "provider_test" not in (await client.post("/v1/chat/completions", json=payload())).json()
                report = await service.apply_frontend_atoms(target, base_identity=base.identity, verify=lambda _: True)
                assert set(report["retained_state"]) == {"admission_gate", "engine_executor"}
                assert service.gate is gate and service.executor is executor
                assert (await client.post("/v1/chat/completions", json=payload())).json()["provider_test"] is True
    asyncio.run(scenario())


def test_http_owner_rejects_stale_engine_generation(tmp_path):
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            service = app.state.service
            await service.run(service.engine_atoms.unregister, "service_engine")
            with pytest.raises(RuntimeError, match="stale Unit service reference"):
                await service.run(service._invoke, "complete", None)
            assert not engine.started.is_set()
    asyncio.run(scenario())


def test_authenticated_scheduler_change_and_runtime_inspection(tmp_path):
    async def scenario():
        cfg = ServerConfig(str(tmp_path), served_model_name="qwen-test")
        engine = TestEngine(cfg)
        base = "a" * 64
        calls = []
        def change(profile, *, base_identity):
            assert not app.state.service.ready
            calls.append((profile, base_identity, threading.get_ident()))
            return {"action": "empty_policy_rebind"}
        engine.apply_scheduler_profile = change
        engine.apply_healthy = lambda: True
        engine.inspect_atoms = lambda: {"scheduler": {"identity": base}}
        app = create_app(cfg, lambda _: engine, internal_token="test-secret")
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                auth = {"Authorization": "Bearer test-secret"}
                payload_change = {"profile": "greedy", "base_identity": base}
                assert (await client.get("/internal/atoms")).status_code == 401
                assert (await client.post("/internal/atoms/scheduler", json=payload_change)).status_code == 401
                assert (await client.get("/internal/atoms", headers=auth)).json()["runtime"]["scheduler"]["identity"] == base
                response = await client.post("/internal/atoms/scheduler", json=payload_change, headers=auth)
                assert response.status_code == 200 and response.json()["action"] == "empty_policy_rebind"
                assert calls == [("greedy", base, engine.calls[0][1])]
                assert (await client.post("/internal/atoms/scheduler", json={**payload_change, "code": "x"}, headers=auth)).status_code == 409
                assert len(calls) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["refuse", "wait", "force"])
def test_drain_modes_keep_admission_closed_until_request_released(tmp_path, mode):
    from nanoxpu.server.engine import EndedByChange
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            service = app.state.service
            released = threading.Event()
            engine.release.clear()
            def complete_abortable(request, stop):
                engine.started.set()
                try:
                    while not engine.release.wait(0.01):
                        if stop.is_set():
                            raise EndedByChange("ended by change")
                    return engine.complete(request)
                finally:
                    released.set()
            engine.complete_abortable = complete_abortable
            def change(profile, *, base_identity):
                assert released.is_set() and not service.ready
                return {"action": "empty_apply"}
            engine.apply_scheduler_profile = change
            engine.apply_healthy = lambda: True
            request = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
            assert await asyncio.to_thread(engine.started.wait, 2)
            try:
                if mode == "refuse":
                    with pytest.raises(RuntimeError, match="busy"):
                        await service.apply_scheduler_profile("greedy", base_identity="old")
                    assert service.ready and not released.is_set()
                    engine.release.set()
                    assert (await request).status_code == 200
                else:
                    applying = asyncio.create_task(service.apply_scheduler_profile(
                        "greedy", base_identity="old", wait_seconds=2, force=mode == "force"))
                    await asyncio.sleep(0)
                    assert not service.ready
                    assert (await client.get("/ready")).status_code == 503
                    if mode == "wait":
                        assert not released.is_set()
                        engine.release.set()
                    response = await request
                    result = await applying
                    assert result["drain_outcomes"]["outcome"] == ("aborted" if mode == "force" else "finished")
                    assert response.status_code == (503 if mode == "force" else 200)
                    if mode == "force":
                        assert response.json()["error"]["code"] == "ended_by_change"
                        assert response.headers["retry-after"] == "1"
                    assert service.ready and not service.failed
            finally:
                engine.release.set()
    asyncio.run(scenario())


def test_force_drain_refuses_engine_without_cooperative_abort(tmp_path):
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            service = app.state.service
            engine.release.clear()
            engine.apply_scheduler_profile = lambda *_args, **_kwargs: pytest.fail("must not apply")
            engine.apply_healthy = lambda: True
            task = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
            assert await asyncio.to_thread(engine.started.wait, 2)
            try:
                with pytest.raises(RuntimeError, match="cannot be force-drained"):
                    await service.apply_scheduler_profile("greedy", base_identity="old", force=True)
                assert service.ready and service.active is not None
            finally:
                engine.release.set()
            assert (await task).status_code == 200
    asyncio.run(scenario())


@pytest.mark.parametrize("force", [False, True])
def test_drain_timeout_does_not_cancel_owner_thread_or_apply(tmp_path, force):
    async def scenario():
        async with client_for(tmp_path) as (client, app, engine):
            service = app.state.service
            engine.release.clear()
            engine.complete_abortable = lambda request, stop: engine.complete(request)
            engine.apply_scheduler_profile = lambda *_a, **_kw: pytest.fail("must not apply")
            engine.apply_healthy = lambda: True
            request = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
            assert await asyncio.to_thread(engine.started.wait, 2)
            try:
                with pytest.raises(TimeoutError):
                    await service.apply_scheduler_profile("greedy", base_identity="old",
                                                          wait_seconds=0.01, force=force)
                assert service.active is not None and not service.active.done()
                assert service.failed is force and service.ready is not force
            finally:
                engine.release.set()
            await request
    asyncio.run(scenario())
