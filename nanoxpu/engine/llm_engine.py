import atexit
import pickle
from dataclasses import dataclass, fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanoxpu.config import Config, config_store
from nanoxpu.sampling_params import SamplingParams
from nanoxpu.engine.sequence import Sequence
from nanoxpu.engine.scheduler import Scheduler
from nanoxpu.engine.model_runner import ModelRunner
from nanoxpu.engine.process_lifecycle import WorkerProcesses
from nanoxpu.engine.host_step import HostStep
from nanoxpu.execution_epoch import StepEpoch
from nanoxpu.atoms import Bound, Plan, change_plan
from nanoxpu.atom_registry import bind_registered, select_factories
from nanoxpu.atom_catalog import host_plan, scheduler_profile_plan, worker_execution_plan
from nanoxpu.atom_manifest import parse_manifest
from nanoxpu.change_journal import ChangeJournal, process_stamp, require_stopped
from nanoxpu.source_snapshot import restore_snapshots, add_snapshots
from nanoxpu.deployment.state import state_root


@dataclass(frozen=True)
class PreparedChange:
    scope: str
    target: Plan | str
    base_identity: str
    epoch: int
    step: StepEpoch
    config_epoch: int
    affected: tuple[str, ...]


class LLMEngine:

    @classmethod
    def recover_group(cls, model, *, instance_id, txid, verify, **options):
        """Take over a lost coordinator in a fresh process, never on surviving ranks."""
        from nanoxpu.engine.identity import new_identity
        journal = ChangeJournal.for_instance(instance_id)
        previous = journal.read()
        if (not previous or previous["txid"] != txid or previous["phase"] == "resumed"
                or previous["mode"] != "apply" or not callable(verify)):
            raise ValueError("expected an unresolved apply and independent recovery verifier")
        world = options.get("tensor_parallel_size", 1)
        if (not previous["generation"] or previous.get("base_epoch") is None
                or len(previous["processes"]) != world or not previous.get("plans")):
            raise ValueError("recovery requires complete recorded group and plan evidence")
        def stopped():
            require_stopped(previous["processes"])
            require_stopped(previous.get("recovery_processes", ()))
            return True
        stopped()
        return cls(model, instance_id=instance_id, engine_generation=new_identity(),
                   recovery_stopped=stopped, recovery_verify=verify, recovery_record=previous,
                   restart_candidate=False, **options)

    def __init__(self, model, *, worker_manifest=None, worker_providers=(),
                 host_manifest=None, host_providers=(), worker_snapshot_store=None, recovery_stopped=None,
                 recovery_verify=None, recovery_record=None, restart_candidate=False, track_trial=False, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self._startup = None
        if track_trial or config.device == "cpu":
            from nanoxpu.trial import startup_inputs
            self._startup = startup_inputs(config, untracked=not track_trial)
        self._trial_inputs = self._startup if track_trial else None
        self._scheduler_profile = config.scheduler_policy
        self.host_context_store = config_store(config)
        self._launch_config = config
        worker_count = [config.tensor_parallel_size]
        worker_options = {}
        journal = ChangeJournal.for_instance(config.instance_id)
        previous = journal.read()
        if recovery_record is not None and previous != recovery_record:
            raise RuntimeError("recovery transaction changed before startup")
        recovering = previous is not None and previous["phase"] != "resumed"
        if previous is not None and not recovering:
            require_stopped(previous.get("processes", ()))
        if recovering and (not callable(recovery_stopped) or not callable(recovery_verify)):
            raise RuntimeError("prior change requires explicit verified restart recovery")
        context = previous.get("context") if recovering else None
        if recovering and config.device == "cpu" and not context:
            raise ValueError("CPU recovery requires a recorded execution context")
        if context:
            from nanoxpu.trial import digest, launch_settings
            if (context["startup"] != digest(self._startup) or not previous.get("trials")
                    or context["launch"] != launch_settings(config, config.scheduler_policy)):
                raise ValueError("recovery execution context mismatch")
        if restart_candidate and not recovering:
            raise ValueError("restart candidate requires a pending journal")
        if worker_manifest is None and previous is not None:
            worker_manifest = journal.selected_plan(candidate=restart_candidate)
        if worker_manifest is not None or worker_providers:
            default = worker_execution_plan(config)
            selected = worker_manifest if isinstance(worker_manifest, Plan) else (
                parse_manifest(worker_manifest) if worker_manifest is not None else default)
            store = worker_snapshot_store or state_root() / "provider-snapshots"
            providers = add_snapshots(tuple(worker_providers), restore_snapshots(selected, store))
            # Validate before starting any rank. Real factories are bound inside
            # ModelRunner; this preflight imports no manifest-selected code.
            select_factories(default, {a.id: lambda _: Bound(None) for a in default.atoms},
                             selected=selected, alternatives=providers)
            if previous is not None:
                expected = previous["target"] if restart_candidate else previous["identity"]
                if selected.identity != expected:
                    raise ValueError("startup plan differs from durable change identity")
            worker_options = {"selected_plan": selected, "providers": providers}
            if previous is not None:
                key = "target_epoch" if restart_candidate or previous["decision"] == "commit" else "base_epoch"
                worker_options["initial_epoch"] = previous.get(key) or 0
            if config.tensor_parallel_size > 1:
                try:
                    pickle.dumps(worker_options)
                except Exception as exc:
                    raise ValueError("TP provider factories must be spawn-picklable") from exc
        if recovering:
            selected = worker_options.get("selected_plan")
            if selected is None:
                raise RuntimeError("recovery requires a reconstructible selected manifest")
            journal.prepare_restart(identity=selected.identity, generation=config.engine_generation,
                                    stopped=recovery_stopped, candidate=restart_candidate, expected=previous)
        Sequence.block_size = config.kvcache_block_size
        self.workers = WorkerProcesses()
        self.ps = self.workers.processes
        self.events = []
        self.change_peers = []
        ctx = mp.get_context("spawn")
        self._host_started = False

        def start_workers():
            for i in range(1, worker_count[0]):
                event = ctx.Event()
                parent, child = ctx.Pipe()
                self.change_peers.append(parent)
                try:
                    options = {**worker_options, "change_conn": child}
                    process = ctx.Process(target=ModelRunner, args=(config, i, event), kwargs=options)
                    self.workers.start(process)
                    if recovering:
                        journal.register_recovery_process(config.engine_generation, process_stamp(process.pid))
                finally:
                    child.close()
                self.events.append(event)

        def stop_workers():
            try:
                self.workers.stop(timeout=5 if self._host_started else 1, graceful=self._host_started)
            finally:
                for conn in self.change_peers:
                    conn.close()

        def bind_runner(_):
            options = dict(worker_options)
            if self.change_peers:
                options["change_peers"] = tuple(self.change_peers)
            runner = ModelRunner(config, 0, self.events, **options)
            return Bound(runner, lambda: runner.call("exit"))

        def bind_tokenizer(deps):
            model_path = deps.context.config("model")
            return Bound(AutoTokenizer.from_pretrained(model_path, use_fast=True))

        def bind_workers(deps):
            worker_count[0] = deps.context.config("tensor_parallel_size")
            return Bound(self.workers, stop_workers, start_workers)

        def bind_scheduler(deps):
            config.eos = deps["host.tokenizer@1"].eos_token_id
            scheduler = Scheduler(config, context_store=self.host_context_store)
            return Bound(scheduler, scheduler.close)

        self.host_default_plan = host_plan()
        self.host_providers = tuple(host_providers)
        self.host_factories = {
            "host_workers": bind_workers,
            "host_runner": bind_runner,
            "host_tokenizer": bind_tokenizer,
            "host_scheduler": bind_scheduler,
            "host_step": lambda deps: Bound(HostStep(deps.context.reference("host.scheduler@1"),
                                                     deps.context.reference("host.runner@1"))),
        }
        selected_host = host_manifest if isinstance(host_manifest, Plan) else (
            parse_manifest(host_manifest) if host_manifest is not None else None)
        self.host_atoms = bind_registered(self.host_default_plan, self.host_factories,
                                          selected=selected_host, alternatives=self.host_providers,
                                          config_store=self.host_context_store)
        try:
            self.host_atoms.start()
            self.model_runner = self.host_atoms.get("host.runner@1")
            self.tokenizer = self.host_atoms.get("host.tokenizer@1")
            self.scheduler = self.host_atoms.get("host.scheduler@1")
            self.host_step = self.host_atoms.reference("host.step@1")
            self._host_started = True
            if recovering:
                identity = worker_options["selected_plan"].identity
                if context:
                    store = self.host_context_store
                    store.commit(store.stage({"max_num_seqs": context["limit"]}, base_epoch=0))
                reports = self._checked_group()
                epoch = worker_options.get("initial_epoch", 0)
                def matches_trial():
                    if not context:
                        return True
                    from nanoxpu.trial import group_record
                    snap = {"host": self.host_atoms.snapshot(), "scheduler": self.scheduler.runtime_snapshot(),
                            "local_worker": reports[0]}
                    key = "target" if restart_candidate or previous["decision"] == "commit" else "base"
                    return group_record(self, snap, self._startup)["identity"] == previous["trials"][key]
                def check_restart():
                    if not matches_trial() or recovery_verify(self.model_runner, reports) is not True:
                        return False
                    return self._checked_group() == reports and self.scheduler.step_epoch.number == 0 and matches_trial()
                journal.accept_restart(identity=identity, generation=config.engine_generation,
                                       verified=check_restart,
                                       epoch=epoch, reports=reports)
        except BaseException:
            # Retain original bounded child-process cleanup if runner startup
            # or a dependent close fails. Do not claim device state is fenced.
            try:
                if self._host_started:
                    self.host_atoms.close()
            finally:
                self.workers.stop(timeout=1)
                for conn in self.change_peers:
                    conn.close()
            raise
        self._closed = False
        self._closing = False
        self._applying = False
        self._in_step = False
        self._execution_failed = False
        self._prepared = None
        atexit.register(self.exit)

    def exit(self):
        if self._closed:
            return
        self.host_atoms._check_owner()
        if self._applying or self._in_step or self._closing:
            raise RuntimeError("host is executing a step or change")
        self._closing = self._execution_failed = True
        self._prepared = None
        try:
            self.host_atoms.close()
            self.host_step = None
            self.model_runner = None
            self._closed = True
            atexit.unregister(self.exit)
        except BaseException:
            if self.change_peers:
                # Never redispatch a collective exit to a partially stopped group.
                atexit.unregister(self.exit)
                self.workers.stop(timeout=5, graceful=True)
                for conn in self.change_peers:
                    conn.close()
            else:
                # The single owner can retry only the unfinished close operations.
                self._closing = False
            raise

    def _checked_group(self):
        step = self.scheduler.step_epoch
        reports = self.model_runner.inspect_group()
        if len(reports) != self._launch_config.tensor_parallel_size:
            raise RuntimeError("incomplete execution group")
        for rank, report in enumerate(reports):
            if type(report.get("rank")) is not int or report["rank"] != rank:
                raise RuntimeError("unexpected execution rank")
            if report.get("ready") is not True or report.get("change_failed") is not False:
                raise RuntimeError("execution rank is not healthy")
            step.require(StepEpoch(report["generation"], report["completed_steps"]))
        return reports

    def inspect_atoms(self):
        """Read rank identities at the Scheduler's completed execution step."""
        self.host_atoms._check_owner()
        if self._applying or self._in_step:
            raise RuntimeError("cannot inspect a group during an active step/change")
        try:
            workers = self._checked_group()
        except BaseException:
            self._execution_failed = True
            if self.change_peers:
                self.workers.stop(timeout=1)
            raise
        return {"host": self.host_atoms.snapshot(), "scheduler": self.scheduler.runtime_snapshot(),
                "local_worker": workers[0], "workers": workers}

    def _require_serving(self):
        self.host_atoms._check_owner()
        if self._closed or self._applying or self._in_step or self._execution_failed:
            raise RuntimeError("host admission is closed")

    def _check_step(self):
        if self.scheduler.step_epoch != self.model_runner.step_epoch:
            self._execution_failed = True
            raise RuntimeError("execution step epoch mismatch; restart required")

    def _empty_for_change(self):
        self._check_step()
        manager = self.scheduler.block_manager
        return (not self._closed and not self._in_step and not self._execution_failed
                and not self.scheduler.policy_failed and self.scheduler.is_finished()
                and not manager.used_block_ids and not any(b.ref_count for b in manager.blocks))

    def stage_worker_source(self, atom_id, path, *, entry="build"):
        self._require_serving()
        return self.model_runner.stage_source(atom_id, path, entry=entry)

    def _change_fence(self):
        snap = self.inspect_atoms()
        return tuple((scope["instance_id"], scope["epoch"], scope["plan_identity"],
                      tuple(a["instance_id"] for a in scope["atoms"]))
                     for scope in (snap["host"], snap["scheduler"], *snap["workers"]))

    def _change_factories(self, scope, target):
        if scope == "scheduler":
            return {}
        if scope == "worker":
            runner = self.model_runner
            return runner.change_factories(target, runner.providers)
        return select_factories(self.host_default_plan, self.host_factories,
                                selected=target, alternatives=self.host_providers)[1]

    def prepare_change(self, scope, target, *, base_identity, verify=None, base_epoch=None, base_trial=None):
        """Inspect one trusted change without unloading Units or opening a rank transaction."""
        self._require_serving()
        if self._prepared is not None:
            raise RuntimeError("another change is already prepared")
        if not self._empty_for_change():
            raise RuntimeError(f"{scope} change requires empty healthy host")
        if scope not in ("host", "scheduler", "worker"):
            raise ValueError("unknown change scope")
        if scope != "scheduler" and not callable(verify):
            raise TypeError("independent candidate verifier required")
        if scope == "scheduler" and verify is not None:
            raise ValueError("scheduler profiles use the built-in verifier")
        if scope != "scheduler" and not isinstance(target, Plan):
            target = parse_manifest(target)
        runtime = {"host": self.host_atoms, "scheduler": self.scheduler.atoms,
                   "worker": self.model_runner.platform_atoms}[scope]
        if base_epoch is not None and (type(base_epoch) is not int or base_epoch != runtime.epoch):
            raise ValueError(f"stale {scope} epoch")
        if base_identity != runtime.plan.identity:
            raise ValueError(f"stale {scope} plan identity")
        if scope == "worker":
            impact = self.model_runner.plan_change(target, base_identity)
            if impact.get("action") == "restart_group":
                raise ValueError("use prepare_worker_restart for this change")
        elif scope == "host":
            impact = change_plan(runtime.plan, target)
            if set(impact["affected_atoms"]) - {"host_step"}:
                raise ValueError("host ownership or scheduler changes require their own lifecycle transaction")
        else:
            impact = change_plan(runtime.plan, scheduler_profile_plan(target))
        if base_trial is not None and self.trial_record()["identity"] != base_trial:
            raise ValueError("stale trial identity")
        ticket = PreparedChange(scope, target, base_identity, runtime.epoch, self.scheduler.step_epoch,
                                self.scheduler.context_store.epoch, tuple(impact["affected_atoms"]))
        self._prepared = ticket, self._change_fence(), verify, base_trial, self._change_factories(scope, target)
        return ticket

    def _take_change(self, ticket):
        self._require_serving()
        if self._prepared is None or self._prepared[0] is not ticket:
            raise ValueError("stale or foreign change preparation")
        _, fence, verify, base_trial, factories = self._prepared
        self._prepared = None
        return fence, verify, base_trial, factories

    def abort_change(self, ticket):
        self._take_change(ticket)

    def execute_change(self, ticket):
        fence, verify, base_trial, factories = self._take_change(ticket)
        if (not self._empty_for_change() or ticket.step != self.scheduler.step_epoch
                or ticket.config_epoch != self.scheduler.context_store.epoch or fence != self._change_fence()):
            raise RuntimeError("stale change safe point; prepare again")
        current = self._change_factories(ticket.scope, ticket.target)
        if any(current[key] is not fn for key, fn in factories.items()):
            raise RuntimeError("prepared provider changed; prepare again")
        if base_trial is not None and self.trial_record()["identity"] != base_trial:
            raise ValueError("stale trial identity")
        if ticket.scope == "scheduler":
            return self._commit_config("scheduler_policy", ticket.target, ticket.config_epoch)
        if not ticket.affected:
            return change_plan(ticket.target, ticket.target)
        if ticket.scope == "host":
            return self._execute_host(ticket.target, ticket.base_identity, verify)
        return self._execute_worker(ticket.target, ticket.base_identity, verify, ticket.epoch)

    def apply_worker_atoms(self, target, *, base_identity, verify, base_epoch=None, base_trial=None):
        return self.execute_change(self.prepare_change("worker", target, base_identity=base_identity,
                                   verify=verify, base_epoch=base_epoch, base_trial=base_trial))

    def _recovery_evidence(self, target):
        if self._startup is None:
            return {}
        from nanoxpu.trial import digest, group_record
        record = group_record(self, self.inspect_atoms(), self._startup)
        inputs = record["inputs"]
        candidate = {**inputs, "worker": target.public_dict(),
                     "kernel_locks": self.model_runner.plan_kernel_locks(target)}
        return {"trials": {"base": record["identity"], "target": digest(candidate)},
                "context": {"launch": inputs["launch"], "limit": inputs["max_num_seqs"],
                            "startup": digest(self._startup)}}

    def _execute_worker(self, target, base_identity, verify, base_epoch):
        options = self._recovery_evidence(target)
        self._applying = True
        try:
            # The new numerical implementation may differ; never reuse old
            # computed prefixes, including after a failed candidate.
            self.scheduler.block_manager.invalidate_idle_prefixes()
            return self.model_runner.apply_atoms(target, base_identity=base_identity,
                                                 verify=verify, empty=self._empty_for_change,
                                                 base_epoch=base_epoch, **options)
        finally:
            self._applying = False
            if not self.apply_healthy():
                self._execution_failed = True
                if self.change_peers:
                    self.workers.stop(timeout=1)

    def prepare_worker_restart(self, target, *, base_identity):
        """Persist an empty-group restart candidate, then stop the old engine.

        A fresh process starts the candidate with restart_candidate=True and
        externally verified stop/acceptance callbacks. Failure keeps base as
        the durable restart target; no old/new group may serve concurrently.
        """
        self._require_serving()
        if not self._empty_for_change():
            raise RuntimeError("restart requires empty healthy host")
        if not isinstance(target, Plan):
            target = parse_manifest(target)
        impact = self.model_runner.plan_change(target, base_identity)
        if impact.get("action") != "restart_group":
            raise ValueError("candidate does not require a group restart")
        from uuid import uuid4
        txid = uuid4().hex
        runner = self.model_runner
        runner.change_journal.begin(txid, base_identity, target.identity,
            generation=runner.config.engine_generation,
            plans=(runner.platform_atoms.plan.public_dict(), target.public_dict()), mode="restart",
            processes=[report["process"] for report in self.inspect_atoms()["workers"]],
            step_epoch=self.scheduler.step_epoch.number,
            **self._recovery_evidence(target),
            base_epoch=runner.platform_atoms.epoch, target_epoch=runner.platform_atoms.epoch + 1)
        self.exit()
        return {**impact, "transaction_id": txid, "base_identity": base_identity,
                "target_identity": target.identity, "phase": "pending", "old_group_closed": True}

    def apply_host_atoms(self, target, *, base_identity, verify):
        """Apply registered host orchestration logic while preserving owned resources."""
        return self.execute_change(self.prepare_change("host", target, base_identity=base_identity, verify=verify))

    def _execute_host(self, target, base_identity, verify):
        target, factories = select_factories(self.host_default_plan, self.host_factories,
                                            selected=target, alternatives=self.host_providers)
        impact = change_plan(self.host_atoms.plan, target)
        self._applying = True
        try:
            self.scheduler.block_manager.invalidate_idle_prefixes()
            return self.host_atoms.apply(target, base_identity=base_identity,
                                         replacements={k: factories[k] for k in impact["changed_atoms"]},
                                         quiesce=self._empty_for_change, verify=verify)
        finally:
            self._applying = False
            if self.host_atoms.ready:
                self.host_step = self.host_atoms.reference("host.step@1")
            else:
                self._execution_failed = True
                self.host_step = None

    def trial_record(self):
        from nanoxpu.trial import trial_record
        return trial_record(self)

    def export_trial(self, directory):
        from nanoxpu.trial import export_trial
        return export_trial(self, directory)

    def inspect_config(self):
        self.host_atoms._check_owner()
        return self.scheduler.context_store.inspect()

    def apply_config(self, key, value, *, base_epoch):
        self._require_serving()
        store = self.scheduler.context_store
        decl = store.declarations.get(key)
        if decl is None:
            raise ValueError("unknown runtime config key")
        if decl.binding == "startup":
            raise ValueError(f"{key} requires starting a verified replacement worker")
        if key == "scheduler_policy":
            if type(base_epoch) is not int or base_epoch != store.epoch:
                raise ValueError("stale config epoch")
            self.apply_scheduler_profile(value, base_identity=self.scheduler.atom_plan.identity)
        else:
            self._commit_config(key, value, base_epoch)
        return self.inspect_config()

    def _commit_config(self, key, value, base_epoch):
        store = self.scheduler.context_store
        self._check_step()
        candidate = store.stage({key: value}, base_epoch=base_epoch)
        report = {"action": "no_change"}
        apply = None
        if candidate.rebuild_plans:
            old_value = store.values[key]
            def apply(_candidate):
                nonlocal report
                report = self._apply_scheduler_profile(value, base_identity=self.scheduler.atom_plan.identity)
                return lambda: self._apply_scheduler_profile(
                    old_value, base_identity=self.scheduler.atom_plan.identity)
        store.commit(candidate, apply=apply)
        if candidate.rebuild_plans:
            self.scheduler.record_profile()
        self._scheduler_profile = store.values["scheduler_policy"]
        return report

    def apply_scheduler_profile(self, profile, *, base_identity):
        return self.execute_change(self.prepare_change("scheduler", profile, base_identity=base_identity))

    def _apply_scheduler_profile(self, profile, *, base_identity):
        """Rebind a declared scheduler plan; ConfigStore owns the outer epoch."""
        self._require_serving()
        if not self._empty_for_change():
            raise RuntimeError("scheduler change requires empty healthy host")
        from nanoxpu.engine.policy import FCFSPrefill, GreedyPrefill, PrefillSnapshot, checked_admission
        target = scheduler_profile_plan(profile)
        atom = next(a for a in target.atoms if "sched.prefill@1" in a.provides)
        current = next(a for a in self.scheduler.atom_plan.atoms if "sched.prefill@1" in a.provides)
        decode_atom = next(a for a in self.scheduler.atom_plan.atoms if "sched.decode@1" in a.provides)
        policy = self.scheduler.prefill_policy if current == atom else (
            FCFSPrefill() if profile == "fcfs" else GreedyPrefill())
        expected = 0 if profile == "fcfs" else 2

        def verify(prefill, _decode):
            return (checked_admission(prefill, PrefillSnapshot(2, 5, 0)) == 2 and
                    checked_admission(prefill, PrefillSnapshot(2, 5, 1)) == expected and
                    checked_admission(prefill, PrefillSnapshot(5, 2, 1)) == 2)

        self._applying = True
        try:
            return self.scheduler.apply_policies(
                base_identity=base_identity, prefill=policy, prefill_atom=atom,
                decode=self.scheduler.decode_policy, decode_atom=decode_atom,
                quiesce=self._empty_for_change, verify=verify)
        finally:
            self._applying = False
            if self.scheduler.policy_failed or not self.scheduler.atoms.ready:
                self._execution_failed = True

    def apply_healthy(self):
        return (not self._execution_failed and not self._closed and self.host_atoms.ready and
                self.model_runner.platform_atoms.ready and not getattr(self.model_runner, "change_failed", False))

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        self._require_serving()
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)
        return seq

    def abort_request(self, seq: Sequence):
        self._require_serving()
        self.model_runner.platform_atoms.get("platform.device@1").synchronize()
        self.scheduler.cancel(seq)

    def step(self):
        self._require_serving()
        self._in_step = True
        try:
            expected = self.scheduler.step_epoch.next()
            result = self.host_step.get().run()
            expected.require(self.scheduler.step_epoch)
            expected.require(self.model_runner.step_epoch)
            return result
        except BaseException:
            self._execution_failed = True
            raise
        finally:
            self._in_step = False

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
