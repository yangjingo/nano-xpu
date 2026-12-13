import asyncio
import json

import pytest

from nanoxpu.server.app import create_app
from nanoxpu.server.config import ServerConfig
from nanoxpu.server.drain import DrainPolicy
from tests.helpers.support import TestEngine


@pytest.mark.parametrize("mode,seconds", [("wait", 0), ("force", -1), ("refuse", 1),
                                          ("force", True), ("wait", float("nan")), ("kill", 0)])
def test_policy_contract(mode, seconds):
    with pytest.raises(ValueError):
        DrainPolicy(mode, seconds)


def test_unit_limits_and_durable_drain_receipts(tmp_path, monkeypatch):
    monkeypatch.setenv("NANO_XPU_STATE_DIR", str(tmp_path))
    cfg = ServerConfig(str(tmp_path))
    engine = TestEngine(cfg)
    calls = []
    engine.apply_scheduler_profile = lambda *a, **kw: calls.append(a) or {"action": "ok"}
    engine.apply_healthy = lambda: True
    app = create_app(cfg, lambda _: engine, drain_limits={
        "scheduler:prefill": DrainPolicy("wait", 1), "host:host_step": DrainPolicy()})
    service = app.state.service
    root = tmp_path / "drains" / cfg.instance_id / cfg.engine_generation

    async def scenario():
        async with app.router.lifespan_context(app):
            async def apply(**kw):
                return await service.apply_scheduler_profile("greedy", base_identity="old", **kw)
            for option in ({"force": True}, {"wait_seconds": 2}):
                with pytest.raises(ValueError, match="unit policy"):
                    await apply(**option)
            assert not calls and service.ready
            task = service.gate.claim(lambda: asyncio.sleep(0.02))
            with pytest.raises(RuntimeError, match="busy"):
                await apply()
            assert not calls and not task.cancelled()
            assert json.loads(next(root.glob("*.json")).read_text())["outcome"] == "busy"
            result = await apply(wait_seconds=1)
            report = result["drain_outcomes"]
            assert report["units"] == ["scheduler:prefill", "scheduler:scheduler"]
            assert json.loads((root / (report["drain_id"] + ".json")).read_text()) == report
            assert len(list(root.glob("*.json"))) == 2
            assert service.ready and len(calls) == 1
            def fail(*_):
                raise OSError("disk full")
            monkeypatch.setattr("nanoxpu.server.drain.durable_json", fail)
            with pytest.raises(OSError):
                await apply()
            assert service.ready and len(calls) == 1
    asyncio.run(scenario())
