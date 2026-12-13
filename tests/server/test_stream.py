import asyncio
import json
import threading

import pytest
from starlette.requests import ClientDisconnect

from nanoxpu.server.config import ServerConfig
from nanoxpu.server.engine import CompletionDelta, InvalidRequest
from nanoxpu.server.schema import ChatRequest
from tests.helpers.http import client_for, payload
from tests.helpers.support import TestEngine


class StreamingTestEngine(TestEngine):
    def stream(self, request):
        if request.max_tokens > self.config.max_model_len:
            raise InvalidRequest("test prompt exceeds max_model_len")
        return self.generate()

    def generate(self):
        try:
            yield CompletionDelta("你")
            yield CompletionDelta("好", "stop")
        finally:
            self.calls.append(("stream_closed", threading.get_ident()))


def test_sse_framing_and_validation(tmp_path):
    async def scenario():
        engine = StreamingTestEngine(ServerConfig(str(tmp_path), served_model_name="qwen-test"))
        async with client_for(tmp_path, engine) as (client, _, _):
            invalid = await client.post("/v1/chat/completions", json=payload(stream=True, max_tokens=100_000))
            assert invalid.status_code == 400 and invalid.headers["content-type"] == "application/json"
            response = await client.post("/v1/chat/completions", json=payload(stream=True))
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
            assert events[-1] == "[DONE]"
            chunks = [json.loads(event) for event in events[:-1]]
            assert len({chunk["id"] for chunk in chunks}) == 1
            assert all(chunk["object"] == "chat.completion.chunk" and chunk["model"] == "qwen-test" for chunk in chunks)
            assert [chunk["choices"][0]["delta"] for chunk in chunks] == [
                {"role": "assistant"}, {"content": "你"}, {"content": "好"}, {},
            ]
            assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
            assert (await client.post("/v1/chat/completions", json=payload())).status_code == 200
        assert len({owner for _, owner in engine.calls}) == 1
    asyncio.run(scenario())


def test_disconnect_fences_inflight_step_before_reopening_admission(tmp_path):
    stepped = threading.Event()
    resume = threading.Event()
    generator_closed = threading.Event()

    class BlockingEngine(StreamingTestEngine):
        def generate(self):
            try:
                yield CompletionDelta("first")
                stepped.set()
                assert resume.wait(5)
                yield CompletionDelta("second")
            finally:
                self.calls.append(("stream_closed", threading.get_ident()))
                generator_closed.set()

    async def scenario():
        engine = BlockingEngine(ServerConfig(str(tmp_path), served_model_name="qwen-test"))
        async with client_for(tmp_path, engine) as (client, app, _):
            service = app.state.service
            response = await service.open_stream(ChatRequest.model_validate(payload(stream=True)))
            task = service.active

            async def receive():
                raise AssertionError("ASGI 2.4 signals disconnect through send")

            async def send(message):
                if b'"content": "first"' in message.get("body", b""):
                    assert await asyncio.to_thread(stepped.wait, 2)
                    raise OSError("client disconnected")

            try:
                with pytest.raises(ClientDisconnect):
                    await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
                busy = await client.post("/v1/chat/completions", json=payload(stream=True))
                assert busy.status_code == 429 and busy.headers["retry-after"] == "1"
                assert not generator_closed.is_set() and service.active is task
            finally:
                resume.set()
            await asyncio.wait_for(asyncio.shield(task), timeout=2)
            assert generator_closed.is_set()
            assert (await client.post("/v1/chat/completions", json=payload())).status_code == 200
        assert len({owner for _, owner in engine.calls}) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("consume", [False, True])
def test_force_stream_drain_fences_native_step_and_unblocks_backpressure(tmp_path, consume):
    stepped, resume, closed = threading.Event(), threading.Event(), threading.Event()

    class BlockingEngine(StreamingTestEngine):
        def generate(self):
            try:
                stepped.set()
                assert resume.wait(5)
                yield CompletionDelta("discarded")
                yield CompletionDelta("unexpected")
            finally:
                closed.set()

    async def scenario():
        engine = BlockingEngine(ServerConfig(str(tmp_path), served_model_name="qwen-test"))
        async with client_for(tmp_path, engine) as (client, app, _):
            service = app.state.service
            engine.apply_scheduler_profile = lambda *_a, **_kw: (
                {"action": "empty_apply"} if closed.is_set() else pytest.fail("unfenced apply"))
            engine.apply_healthy = lambda: True
            response = await service.open_stream(ChatRequest.model_validate(payload(stream=True)))
            frames = response.body_iterator
            if consume:
                assert "assistant" in await anext(frames)
            assert await asyncio.to_thread(stepped.wait, 2)
            task = asyncio.create_task(service.apply_scheduler_profile(
                "greedy", base_identity="old", force=True, wait_seconds=2))
            try:
                await asyncio.sleep(0)
                assert not service.ready and not closed.is_set() and not task.done()
                resume.set()
                result = await task
                assert result["drain_outcomes"]["outcome"] == "aborted"
                assert closed.is_set() and service.ready
                assert "ended_by_change" in await anext(frames)
                with pytest.raises(StopAsyncIteration):
                    await anext(frames)
            finally:
                resume.set()
    asyncio.run(scenario())


def test_force_stream_drain_close_failure_blocks_apply(tmp_path):
    stepped, resume = threading.Event(), threading.Event()

    class FailingCloseEngine(StreamingTestEngine):
        def generate(self):
            try:
                stepped.set()
                assert resume.wait(5)
                yield CompletionDelta("discarded")
            finally:
                raise RuntimeError("injected close failure")

    async def scenario():
        engine = FailingCloseEngine(ServerConfig(str(tmp_path), served_model_name="qwen-test"))
        async with client_for(tmp_path, engine) as (_, app, _):
            service = app.state.service
            engine.apply_scheduler_profile = lambda *_a, **_kw: pytest.fail("unfenced apply")
            await service.open_stream(ChatRequest.model_validate(payload(stream=True)))
            assert await asyncio.to_thread(stepped.wait, 2)
            task = asyncio.create_task(service.apply_scheduler_profile(
                "greedy", base_identity="old", force=True, wait_seconds=2))
            try:
                await asyncio.sleep(0)
                resume.set()
                with pytest.raises(RuntimeError, match="engine failed during drain"):
                    await task
                assert service.failed and not service.ready
            finally:
                resume.set()
    asyncio.run(scenario())
