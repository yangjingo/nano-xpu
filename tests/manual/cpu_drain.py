"""Pause after a real model step to exercise admission changes without timing races."""
import asyncio
import json
from threading import Event

import httpx

from nanoxpu.atom_catalog import scheduler_profile_plan
from nanoxpu.server.app import create_app
from nanoxpu.server.config import ServerConfig
from nanoxpu.server.engine import NanoEngine


async def exercise_drain(model, messages, reference, expected):
    entered, release = Event(), Event()
    release.set()

    class PausingEngine(NanoEngine):
        def start(self):
            super().start()
            step = self.llm.step
            def pause():
                result = step()
                if not release.is_set():
                    entered.set()
                    if not release.wait(120):
                        raise TimeoutError("missing test barrier release")
                return result
            self.llm.step = pause

        def checkpoint(self):
            assert self.llm._empty_for_change()
            return self.llm.scheduler.atom_plan.identity, self.llm.scheduler.step_epoch.number

    config = ServerConfig(model, device="cpu", max_model_len=512, max_num_batched_tokens=128,
                          max_num_seqs=2, cpu_kv_blocks=8)
    app = create_app(config, PausingEngine)
    service = app.state.service
    body = {"model": config.served_model_name, "messages": messages, "max_tokens": len(reference), "temperature": 0}
    path = "/v1/chat/completions"
    reports = {}
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False) as client:
        def check(reply):
            assert reply.status_code == 200 and reply.json()["choices"][0]["message"]["content"] == expected
            assert reply.json()["usage"]["completion_tokens"] == len(reference)

        for force, target in ((False, "greedy"), (True, "fcfs")):
            base, step = await service.run(service.engine.checkpoint)
            entered.clear()
            release.clear()
            request = asyncio.create_task(client.post(path, json=body))
            try:
                assert await asyncio.to_thread(entered.wait, 90)
                try:
                    await service.apply_scheduler_profile(target, base_identity=base)
                except RuntimeError as exc:
                    assert "busy" in str(exc) and service.last_drain["outcome"] == "busy"
                    assert service.ready and not request.done()
                else:
                    raise AssertionError("active request was not protected")
                change = asyncio.create_task(service.apply_scheduler_profile(
                    target, base_identity=base, wait_seconds=90, force=force))
                await asyncio.sleep(0)
                assert not change.done() and not request.done() and not service.ready
                assert (await client.post(path, json=body)).status_code == 503
            finally:
                release.set()
            reply, change_result = await asyncio.gather(request, change)
            receipt = change_result["drain_outcomes"]
            assert receipt["admitted"] == 1 and receipt["outcome"] == ("aborted" if force else "finished")
            stored = service.drain_ref.get().directory / (receipt["drain_id"] + ".json")
            assert json.loads(stored.read_text(encoding="utf-8")) == receipt
            if force:
                assert reply.status_code == 503 and reply.json()["error"]["code"] == "ended_by_change"
            else:
                check(reply)
            plan, completed = await service.run(service.engine.checkpoint)
            assert plan == scheduler_profile_plan(target).identity != base
            assert completed - step == (1 if force else len(reference))
            assert service.ready and service.active is None and not service.failed
            check(await client.post(path, json=body))
            reports[receipt["mode"]] = {"outcome": receipt["outcome"], "steps": completed - step,
                                        "old_request": reply.status_code, "resumed": target}
    return reports
