import asyncio
from functools import partial
from nanoxpu.server.drain import Drain, DrainPolicy
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import logging
import hmac
import os
from threading import Event

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing import Literal

from nanoxpu.server.engine import InvalidRequest, EndedByChange
from nanoxpu.server.metadata import Capabilities, server_info
from nanoxpu.kv.leases import LeaseCapacityError
from nanoxpu.server.admission import AdmissionGate, AdmissionBusy, AdmissionClosed
from nanoxpu.server.codec import RequestCodec
from nanoxpu.atom_catalog import frontend_plan, service_engine_plan
from nanoxpu.atom_registry import select_factories
from nanoxpu.atoms import Bindings, Bound, Plan, change_plan
from nanoxpu.atom_manifest import parse_manifest
from nanoxpu.unit_runtime import UnitRuntime, UnitSpec

logger = logging.getLogger(__name__)


def error(status, message, code):
    headers = {"Retry-After": "1"} if status in (429, 503) else None
    return JSONResponse(
        status_code=status, headers=headers,
        content={"error": {"message": message, "type": "server_error" if status >= 500 else "invalid_request_error", "code": code}},
    )


class ChatStreamResponse(StreamingResponse):
    def __init__(self, outgoing, task, disconnect):
        self.completed = False
        self.task = task
        self.disconnect = disconnect

        async def frames():
            while True:
                frame, self.completed = await outgoing.get()
                if self.completed:
                    # Publish the terminal event only after the producer released admission.
                    await asyncio.shield(self.task)
                yield frame
                if self.completed:
                    break

        super().__init__(frames(), media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            if not self.completed and not self.task.done():
                self.disconnect()


class SchedulerChange(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    profile: Literal["fcfs", "greedy"]
    base_identity: str = Field(pattern=r"^[a-f0-9]{64}$")
    wait_seconds: float = Field(default=0, ge=0, le=3600, allow_inf_nan=False)
    force: bool = False


class EngineService:
    def __init__(self, config, factory, on_fatal, *, frontend_manifest=None, frontend_providers=(), drain_limits=()):
        self.config = config
        self.factory = factory
        self.on_fatal = on_fatal
        def bind_executor(_):
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nano-engine")
            return Bound(executor, lambda: executor.shutdown(wait=True))

        self.frontend_default_plan = frontend_plan()
        self.frontend_providers = tuple(frontend_providers)
        self.frontend_factories = {
            "drain": lambda deps: Bound(Drain(deps["frontend.gate@1"], config, drain_limits)),
            "admission_gate": lambda _: Bound(AdmissionGate()),
            "engine_executor": bind_executor,
            "request_codec": lambda _: Bound(RequestCodec(config)),
            "engine_service": lambda _: Bound(self),
        }
        selected = frontend_manifest if isinstance(frontend_manifest, Plan) else (
            parse_manifest(frontend_manifest) if frontend_manifest is not None else None)
        self._initial_plan, self._initial_factories = select_factories(
            self.frontend_default_plan, self.frontend_factories, selected=selected, alternatives=self.frontend_providers)
        self.frontend_atoms = self.gate = None
        self.engine = None
        self.engine_atoms = None
        self.capabilities = None
        self.maintenance_task = None
        self.drain_task = None
        self.change_lock = asyncio.Lock()
        self.closing = False

    @property
    def codec(self):
        return self.codec_ref.get()

    @property
    def last_drain(self):
        return self.drain_ref.get().last

    @property
    def ready(self):
        return self.gate is not None and self.gate.ready

    @ready.setter
    def ready(self, value):
        if self.gate is not None:
            self.gate.ready = value
        elif value:
            raise RuntimeError("frontend not started")

    @property
    def failed(self):
        return self.gate is not None and self.gate.failed

    @property
    def active(self):
        return self.gate.active if self.gate is not None else None

    async def run(self, function, *args):
        return await asyncio.get_running_loop().run_in_executor(self.executor, function, *args)

    def _invoke(self, method, *args, **kwargs):
        # Resolve on the engine owner thread, never on the HTTP event loop.
        return getattr(self.engine_ref.get(), method)(*args, **kwargs)

    def initialize(self):
        self.engine = self.factory(self.config)
        engine = self.engine
        impl = f"{type(engine).__module__}.{type(engine).__qualname__}"

        def bind_metadata(deps):
            capabilities = getattr(deps.context.reference("service.engine@1").get(), "capabilities", None)
            capabilities = Capabilities.model_validate(capabilities) if capabilities is not None else None
            if self.config.role != "colocated" and (
                capabilities is None or not capabilities.connector_ready
                or capabilities.transport == "none" or capabilities.layout_digest is None
            ):
                raise RuntimeError("P/D cannot become ready without an initialized connector and KV layout")
            return Bound(capabilities)

        self.service_plan = service_engine_plan(impl)
        self.engine_atoms = UnitRuntime(raise_on_failure=True)
        factories = {"service_engine": lambda _: Bound(engine, engine.close, engine.start),
                     "service_capabilities": bind_metadata}
        shards = [(UnitSpec(atom, factories[atom.id]),) for atom in reversed(self.service_plan.atoms)]
        self.engine_atoms.execute(self.engine_atoms.prepare(shards, expected_epoch=0))
        self.engine_ref = self.engine_atoms.reference("service.engine@1")
        self.capabilities = self.engine_atoms.use("service.capabilities@1")

    def close_engine(self):
        if self.engine_atoms is not None:
            self.engine_atoms.close()
        self.engine = None

    async def runtime_snapshot(self):
        def inspect_engine():
            result = self.engine_atoms.plan_snapshot(self.service_plan)
            engine = self.engine_ref.get()
            snapshot = getattr(engine, "inspect_atoms", None) or getattr(engine, "runtime_snapshot", None)
            return {"binding": result, "runtime": snapshot() if callable(snapshot) else None}

        engine = await self.run(inspect_engine) if self.engine_atoms is not None else None
        return {"frontend": self.frontend_atoms.snapshot(), "engine": engine["binding"] if engine else None,
                "runtime": engine["runtime"] if engine else None}

    async def start(self):
        # App construction and ASGI lifespan need not run on the same thread.
        if self.frontend_atoms is not None or self.closing:
            raise RuntimeError("service cannot be started twice")
        self.frontend_atoms = Bindings(self._initial_plan, self._initial_factories)
        self.frontend_atoms.start()
        self.gate = self.frontend_atoms.get("frontend.gate@1")
        self.executor = self.frontend_atoms.get("frontend.executor@1")
        self.codec_ref = self.frontend_atoms.reference("frontend.codec@1")
        self.drain_ref = self.frontend_atoms.reference("frontend.drain@1")
        await self.run(self.initialize)
        self.ready = True
        from nanoxpu.deployment.state import OWNER_ENV
        if self.config.role == "colocated" and self.config.cluster_id and os.environ.get(OWNER_ENV):
            self.drain_task = asyncio.create_task(self._watch_drain(os.environ[OWNER_ENV]))
        if callable(getattr(self.engine, "tick", None)):
            self.maintenance_task = asyncio.create_task(self.maintain())

    async def _watch_drain(self, owner):
        from nanoxpu.deployment.state import durable_json, read_json, safe_name
        directory = self.drain_ref.get().directory
        try:
            while not self.closing:
                await asyncio.sleep(0.1)
                command = read_json(directory / "command.json")
                if command is None:
                    continue
                if command["owner"] != owner or command["generation"] != self.config.engine_generation:
                    raise RuntimeError("stale drain owner")
                async with self.change_lock:
                    if self.closing or self.failed or not self.ready:
                        return
                    self.ready = False
                    policy = DrainPolicy("wait", command["seconds"])
                    try:
                        report = await self.drain({"*"}, policy, safe_name(command["transaction"]))
                    except asyncio.TimeoutError:
                        # Keep ownership and admission closed. Publish a proof only
                        # after the original producer independently finishes.
                        if self.active is not None:
                            await asyncio.shield(self.active)
                        if self.failed or self.closing:
                            return
                        report = await self.drain({"*"}, policy, command["transaction"])
                    if not self.failed and not self.closing:
                        durable_json(directory / "ack.json", report)
                    return
        except Exception:
            # Only explicit recovery may stop this generation. Never acknowledge a timeout.
            self.ready = False
            logger.error("Deployment drain unconfirmed; admission remains closed")

    def fail(self):
        if self.gate.fail():
            self.on_fatal()

    async def maintain(self):
        try:
            while self.ready:
                await asyncio.sleep(0.1)
                # Allocator references stay on the same thread as start/complete/close.
                if await self.run(self._invoke, "tick") is False:
                    raise RuntimeError("connector quarantined an allocation")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.error("Engine maintenance failed; restart required")
            self.fail()

    async def complete(self, request, stop=None):
        try:
            if stop is None:
                result = await self.run(self._invoke, "complete", request)
            else:
                result = await self.run(self._invoke, "complete_abortable", request, stop)
            return self.codec.response(result)
        except EndedByChange:
            return error(503, "ended: the engine is being changed", "ended_by_change")
        except InvalidRequest as exc:
            return error(400, str(exc), "invalid_request")
        except LeaseCapacityError:
            return error(429, "Pinned KV capacity is busy", "engine_busy")
        except Exception:
            # Exceptions may contain connector metadata; retain the failure class, never request data.
            logger.error("Engine generation failed; restart required")
            self.fail()
            return error(500, "Engine generation failed; restart the server", "engine_failed")

    async def open_stream(self, request):
        generate = getattr(self.engine, "stream", None)
        if self.config.role != "colocated" or self.config.tensor_parallel_size != 1 or not callable(generate):
            return error(400, "Streaming requires a colocated single-rank engine", "invalid_request")

        started = asyncio.get_running_loop().create_future()
        outgoing = asyncio.Queue(maxsize=1)
        stopping = asyncio.Event()
        forced = False

        def abort():
            nonlocal forced
            forced = True
            stopping.set()

        async def put(frame, terminal=False):
            if stopping.is_set():
                return False
            writer = asyncio.create_task(outgoing.put((frame, terminal)))
            stopper = asyncio.create_task(stopping.wait())
            try:
                await asyncio.wait((writer, stopper), return_when=asyncio.FIRST_COMPLETED)
                return not stopping.is_set()
            finally:
                for task in (writer, stopper):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(writer, stopper, return_exceptions=True)

        async def produce():
            iterator = None
            try:
                iterator = await self.run(self._invoke, "stream", request)
                header = self.codec.completion_header("chat.completion.chunk")
                started.set_result(None)
                event = self.codec.stream_event
                await put(event(header, {"role": "assistant"}))
                while not stopping.is_set():
                    delta = await self.run(next, iterator, None)
                    if delta is None or stopping.is_set():
                        break
                    if delta.text and not await put(event(header, {"content": delta.text})):
                        break
                    if delta.finish_reason is not None and not await put(event(header, {}, delta.finish_reason)):
                        break
                await put("data: [DONE]\n\n", True)
            except asyncio.CancelledError:
                # External cancellation is not a positive native completion proof.
                self.fail()
                raise
            except Exception as exc:
                if not started.done() and isinstance(exc, InvalidRequest):
                    started.set_result(error(400, str(exc), "invalid_request"))
                else:
                    logger.error("Engine streaming failed; restart required")
                    self.fail()
                    failure = error(500, "Engine generation failed; restart the server", "engine_failed")
                    if started.done():
                        await put("data: " + failure.body.decode() + "\n\n", True)
                    else:
                        started.set_result(failure)
            finally:
                if iterator is not None:
                    try:
                        await self.run(iterator.close)
                    except Exception:
                        logger.error("Failed to release streaming request; restart required")
                        self.fail()
            if forced:
                failure = error(503, "ended: the engine is being changed", "ended_by_change")
                # A slow/disconnected client must not block resource release.
                # Drop unsent frames, then publish the terminal error without awaiting IO.
                while not outgoing.empty():
                    outgoing.get_nowait()
                outgoing.put_nowait(("data: " + failure.body.decode() + "\n\n", True))
                if not started.done():
                    started.set_result(failure)
                return failure

        task = self.gate.claim(produce, abort=abort)
        try:
            failure = await asyncio.shield(started)
        except asyncio.CancelledError:
            stopping.set()
            raise
        return failure if failure is not None else ChatStreamResponse(outgoing, task, stopping.set)

    async def apply_worker_atoms(self, target, *, base_identity, verify, wait_seconds=0, base_epoch=None, force=False):
        return await self._apply_engine_change("apply_worker_atoms", target, wait_seconds=wait_seconds, force=force,
                                               base_identity=base_identity, verify=verify,
                                               **({} if base_epoch is None else {"base_epoch": base_epoch}))

    async def apply_host_atoms(self, target, *, base_identity, verify, wait_seconds=0, force=False):
        return await self._apply_engine_change("apply_host_atoms", target, wait_seconds=wait_seconds, force=force,
                                               base_identity=base_identity, verify=verify)

    async def apply_scheduler_profile(self, profile, *, base_identity, wait_seconds=0, force=False):
        return await self._apply_engine_change("apply_scheduler_profile", profile, wait_seconds=wait_seconds, force=force,
                                               base_identity=base_identity)

    async def drain(self, units, policy, transaction=None):
        def aborted(result):
            return (isinstance(result, JSONResponse) and result.status_code == 503
                    and b'"ended_by_change"' in result.body)
        return await self.drain_ref(units, policy, fail=self.fail, aborted=aborted, transaction=transaction)

    async def _apply_engine_change(self, method, target, *, wait_seconds, force=False, **kwargs):
        """Trusted owner-process API; drain admitted work before engine changes."""
        policy = DrainPolicy.request(wait_seconds, force)
        async with self.change_lock:
            if self.closing or not self.ready or self.failed or self.config.role != "colocated":
                raise RuntimeError("service unavailable for worker apply")
            operation = getattr(self.engine, method, None)
            if not callable(operation):
                raise RuntimeError("engine does not support requested apply")
            self.ready = False
            attempted = False
            try:
                if method == "apply_scheduler_profile":
                    units = {"scheduler:prefill", "scheduler:scheduler"}
                elif method == "apply_host_atoms":
                    units = {"host:host_step"}
                else:
                    plan = target if isinstance(target, Plan) else (
                        parse_manifest(target) if isinstance(target, dict) else None)
                    units = {"worker:*"}
                    # A queued owner-thread probe can itself block behind the
                    # request we must drain. Use all worker limits while busy.
                    if (self.active is None and plan
                            and callable(getattr(self.engine, "plan_worker_change", None))):
                        impact = await self.run(self._invoke, "plan_worker_change", plan, kwargs["base_identity"])
                        if impact["action"] == "restart_group":
                            raise ValueError("worker change requires restart")
                        if not impact["affected_atoms"]:
                            return impact
                        units = {"worker:" + key for key in impact["affected_atoms"]}
                drain = await self.drain(units, policy)
                if self.closing or self.failed:
                    raise RuntimeError("service stopped during drain")
                # Shield the owner-thread operation. Cancellation must not reopen
                # admission while native code still owns the candidate.
                attempted = True
                work = asyncio.create_task(self.run(partial(self._invoke, method, target, **kwargs)))
                try:
                    return {**await asyncio.shield(work), "drain_outcomes": drain}
                except asyncio.CancelledError:
                    try:
                        await asyncio.shield(work)
                    finally:
                        raise
            finally:
                if not self.closing and not self.failed:
                    if not attempted or await self.run(self._invoke, "apply_healthy"):
                        self.ready = True
                    else:
                        self.fail()

    async def apply_frontend_atoms(self, target, *, base_identity, verify, wait_seconds=0, force=False):
        """Replace trusted request codec logic under the event-loop admission gate."""
        policy = DrainPolicy.request(wait_seconds, force)
        async with self.change_lock:
            if self.closing or not self.ready or self.failed:
                raise RuntimeError("service unavailable for frontend apply")
            if not isinstance(target, Plan):
                target = parse_manifest(target)
            if base_identity != self.frontend_atoms.plan.identity:
                raise ValueError("stale atom plan identity")
            target, factories = select_factories(self.frontend_default_plan, self.frontend_factories,
                                                selected=target, alternatives=self.frontend_providers)
            impact = change_plan(self.frontend_atoms.plan, target)
            if set(impact["affected_atoms"]) - {"request_codec", "engine_service"}:
                raise ValueError("admission and executor ownership changes require restart")
            if "engine_service" in impact["changed_atoms"]:
                raise ValueError("service ownership changes require restart")
            if not impact["affected_atoms"]:
                return impact
            self.ready = False
            try:
                drain = await self.drain({"frontend:" + key for key in impact["affected_atoms"]}, policy)
                if self.closing or self.failed:
                    raise RuntimeError("service stopped during drain")
                result = self.frontend_atoms.apply(
                    target, base_identity=base_identity,
                    replacements={k: factories[k] for k in impact["changed_atoms"]},
                    quiesce=lambda: self.active is None or self.active.done(), verify=verify)
                return {**result, "drain_outcomes": drain}
            finally:
                if self.frontend_atoms.ready:
                    self.codec_ref = self.frontend_atoms.reference("frontend.codec@1")
                    if not self.closing and not self.failed:
                        self.ready = True
                else:
                    self.fail()

    def submit(self, request):
        stop = Event() if callable(getattr(self.engine, "complete_abortable", None)) else None
        return self.gate.claim(lambda: self.complete(request, stop), abort=stop.set if stop is not None else None)

    async def close(self):
        self.closing = True
        self.ready = False
        async with self.change_lock:
            await self._close()

    async def _close(self):
        try:
            if self.drain_task is not None:
                self.drain_task.cancel()
                await asyncio.gather(self.drain_task, return_exceptions=True)
                self.drain_task = None
            if self.maintenance_task is not None:
                self.maintenance_task.cancel()
                try:
                    await self.maintenance_task
                except asyncio.CancelledError:
                    pass
                self.maintenance_task = None
            active = self.active
            if active is not None:
                try:
                    await asyncio.shield(active)
                except asyncio.CancelledError:
                    if not active.cancelled():
                        raise
            if self.engine is not None:
                await self.run(self.close_engine)
        finally:
            if self.frontend_atoms is not None and not self.frontend_atoms.closed:
                self.frontend_atoms.close()


def create_app(config, engine_factory, *, internal_token=None, frontend_manifest=None, frontend_providers=(), drain_limits=()):
    token = os.environ.get("NANO_XPU_INTERNAL_TOKEN", "") if internal_token is None else internal_token

    def authorized(request):
        value = request.headers.get("authorization", "")
        return bool(token) and hmac.compare_digest(value.encode(), ("Bearer " + token).encode())

    @asynccontextmanager
    async def lifespan(app):
        try:
            if config.role != "colocated" and (not token or not config.cluster_id):
                raise RuntimeError("P/D requires deployment credentials and a cluster identity")
            await service.start()
            yield
        finally:
            await service.close()

    app = FastAPI(lifespan=lifespan)
    app.state.on_fatal = lambda: None
    service = EngineService(config, engine_factory, lambda: app.state.on_fatal(),
                            frontend_manifest=frontend_manifest, frontend_providers=frontend_providers, drain_limits=drain_limits)
    app.state.service = service

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, exc):
        message = "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in exc.errors())
        return error(400, message, "invalid_request")

    @app.get("/health")
    async def health():
        return error(503, "Engine failed", "engine_failed") if service.failed else {"status": "ok"}

    @app.get("/ready")
    async def ready():
        return {"status": "ready"} if service.ready else error(503, "Engine not ready", "engine_not_ready")

    @app.get("/v1/models")
    async def models():
        if not service.ready:
            return error(503, "Engine not ready", "engine_not_ready")
        return {"object": "list", "data": [{"id": config.served_model_name, "object": "model", "created": 0, "owned_by": "nano-xpu"}]}

    @app.get("/server_info")
    async def metadata(request: Request):
        if not authorized(request):
            return error(401, "Internal credentials required", "unauthorized")
        if not service.ready:
            return error(503, "Engine not ready", "engine_not_ready")
        return server_info(config, service.capabilities)

    @app.get("/internal/atoms")
    async def inspect_atoms(request: Request):
        if not authorized(request):
            return error(401, "Internal credentials required", "unauthorized")
        if not service.ready:
            return error(503, "Engine not ready", "engine_not_ready")
        return await service.runtime_snapshot()

    @app.post("/internal/atoms/scheduler")
    async def change_scheduler(request: Request):
        if not authorized(request):
            return error(401, "Internal credentials required", "unauthorized")
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > 4096:
                return error(413, "Change request too large", "request_too_large")
        try:
            change = SchedulerChange.model_validate_json(body)
            return await service.apply_scheduler_profile(change.profile, base_identity=change.base_identity,
                                                         wait_seconds=change.wait_seconds, force=change.force)
        except (ValueError, RuntimeError, TimeoutError):
            status = 503 if service.failed else 409
            return error(status, "Scheduler change rejected or unavailable", "change_rejected")

    @app.post("/v1/chat/completions")
    async def chat(http_request: Request):
        if not service.ready:
            return error(503, "Engine not ready", "engine_not_ready")
        if config.role != "colocated" and not authorized(http_request):
            return error(401, "Internal credentials required", "unauthorized")
        try:
            # Bound control payloads before parsing; raw block/tensor data never belongs here.
            body = bytearray()
            async for chunk in http_request.stream():
                body.extend(chunk)
                if len(body) > 1024 * 1024:
                    return error(413, "Request body exceeds 1 MiB", "request_too_large")
            request = service.codec.parse(body, http_request.headers.get("x-request-id"))
        except (ValidationError, ValueError):
            # Do not echo inputs, credentials or remote registration metadata.
            return error(400, "Request does not match the worker role or lease identity", "invalid_request")
        if request.model != config.served_model_name:
            return error(404, "Unknown model", "model_not_found")
        try:
            if request.stream:
                return await service.open_stream(request)
            task = service.submit(request)
        except AdmissionClosed:
            return error(503, "Engine not ready", "engine_not_ready")
        except AdmissionBusy:
            return error(429, "Engine is busy", "engine_busy")
        return await asyncio.shield(task)

    return app
