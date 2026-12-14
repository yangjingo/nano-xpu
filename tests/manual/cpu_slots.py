"""Operator-controlled probes, never Agent-generated candidates or promotion evidence."""
from dataclasses import replace

from nanoxpu.atom_catalog import worker_change
from nanoxpu.atom_registry import Provider
from nanoxpu.atoms import Bound, ServiceRef, resolve
from nanoxpu.campaign import verify_candidate_step
from nanoxpu.engine.rank_change import ChangeRejected


class Probe:
    def __init__(self, delegate, events):
        self.delegate, self.events = delegate, events

    def __getattr__(self, key):
        fn = getattr(self.delegate, key)
        if not callable(fn) or isinstance(fn, ServiceRef):
            return fn
        def invoke(*args, **kwargs):
            self.events.append(key)
            return fn(*args, **kwargs)
        return invoke

    def __call__(self, *args, **kwargs):
        self.events.append("__call__")
        return self.delegate(*args, **kwargs)


def instrument(plan, atom, factory, events):
    candidate = replace(atom, impl="tests.manual.cpu_slots.Probe." + atom.id)
    target = resolve([candidate if a == atom else a for a in plan.atoms], plan.capabilities)

    def build(deps):
        original = factory(deps)
        return Bound(Probe(original.value, events), original.close, original.start)
    return target, Provider(candidate, build)


def exercise_slots(llm, case, generate):
    runner = llm.model_runner
    runtime = runner.platform_atoms
    base = runtime.plan
    baseline = llm.trial_record()["identity"]
    weights = runtime.get("model.weights@1").model
    cache = runtime.get("kv.physical@1").cache
    owners = (next(weights.parameters()).data_ptr(), cache.data_ptr())
    def verify(values):
        return verify_candidate_step(runner, values, [case])
    accepted = {}
    for atom in base.atoms:
        calls = []
        target, provider = instrument(base, atom, runner.default_factories[atom.id], calls)
        impact = worker_change(base, target, tp=False)
        if impact["action"] != "empty_apply":
            continue
        runner.providers += (provider,)
        epoch = runtime.epoch
        try:
            llm.apply_worker_atoms(target, base_identity=base.identity, verify=lambda _: False)
        except ChangeRejected:
            assert runtime.epoch == epoch and llm.trial_record()["identity"] == baseline
            generate()
        else:
            raise AssertionError(f"unverified {atom.id} accepted")
        result = llm.apply_worker_atoms(target, base_identity=base.identity, verify=verify)
        assert result["epoch"] == epoch + 1
        assert set(result["retained_state"]) == {"model_weights", "physical_kv"}
        assert calls and llm.trial_record()["identity"] != baseline
        calls.clear()
        generate()
        assert calls, atom.id
        accepted[atom.id] = sorted(set(calls))
        llm.apply_worker_atoms(base, base_identity=target.identity, verify=verify)
        assert runtime.epoch == epoch + 2 and llm.trial_record()["identity"] == baseline
        assert runtime.get("model.weights@1").model is weights
        assert runtime.get("kv.physical@1").cache is cache
        assert owners == (next(weights.parameters()).data_ptr(), cache.data_ptr())
        generate()
    assert set(accepted) == {"local_ffn", "batch", "cpu_gqa", "dense_ops", "pointwise",
                             "sampler", "model_exec", "step"}
    return accepted


def exercise_host(llm, generate):
    base, calls = llm.host_atoms.plan, []
    step = next(a for a in base.atoms if a.id == "host_step")
    target, probe = instrument(base, step, llm.host_factories[step.id], calls)
    llm.host_providers += (probe,)
    try:
        llm.apply_host_atoms(target, base_identity=base.identity, verify=lambda _: False)
    except ValueError as exc:
        assert "verification failed" in str(exc) and llm.host_atoms.epoch == 0
        generate()
    else:
        raise AssertionError("unverified host probe accepted")
    def linked(values):
        return (values["host.step@1"].runner.get() is llm.model_runner
                and values["host.step@1"].scheduler.get() is llm.scheduler)
    llm.apply_host_atoms(target, base_identity=base.identity, verify=linked)
    generate()
    assert calls and set(calls) == {"run"}
    llm.apply_host_atoms(base, base_identity=target.identity, verify=linked)
    generate()
    return len(calls)


def exercise_scheduler(llm, generate):
    from nanoxpu.atom_catalog import DECODE, PREFILL
    scheduler, events = llm.scheduler, []
    original = scheduler.decode_policy
    probe = Probe(type(original)(), events)
    baseline = scheduler.atom_plan.identity
    candidate = replace(DECODE, impl="tests.manual.cpu_slots.DecodeProbe")
    def apply(atom, decode, accepted):
        return scheduler.apply_policies(base_identity=scheduler.atom_plan.identity,
            prefill=scheduler.prefill_policy, prefill_atom=PREFILL, decode=decode, decode_atom=atom,
            quiesce=llm._empty_for_change, verify=lambda p, d: accepted and d.select((1, 2)) == 1)
    try:
        apply(candidate, probe, False)
    except ValueError as exc:
        assert "verification failed" in str(exc) and scheduler.atom_plan.identity == baseline
        assert scheduler.atoms.epoch == 0 and scheduler.decode_policy is scheduler.atoms.get("sched.decode@1")
        assert type(scheduler.decode_policy) is type(original) and scheduler.decode_policy is not original
        generate()
    else:
        raise AssertionError("unverified decode probe accepted")
    apply(candidate, probe, True)
    events.clear()
    generate()
    assert "select" in events
    apply(DECODE, type(original)(), True)
    generate()
    return len(events)


def cold_start_and_probe(model, case):
    import os
    from nanoxpu import LLM, SamplingParams
    from nanoxpu.atom_catalog import cpu_execution_plan
    from nanoxpu.engine.warmup import WorkerWarmup
    import torch

    def warmup(deps):
        from types import SimpleNamespace
        read = deps.context.config
        options = SimpleNamespace(max_num_seqs=read("max_num_seqs_capacity"), device=read("device"),
                                  max_model_len=read("max_model_len"), max_num_batched_tokens=read("max_num_batched_tokens"))
        return Bound(WorkerWarmup(options, 0, deps["platform.device@1"], deps["exec.batch@1"], deps["model.exec@1"],
                                  deps["sample.tokens@1"], torch.inference_mode))

    calls, base = [], cpu_execution_plan()
    target, provider = instrument(base, next(a for a in base.atoms if a.id == "warmup"), warmup, calls)
    assert worker_change(base, target, tp=False)["action"] == "restart_group"
    llm = LLM(model, device="cpu", max_num_batched_tokens=128, max_num_seqs=2, max_model_len=512,
              cpu_kv_blocks=8, track_trial=True, worker_manifest=target, worker_providers=(provider,))
    try:
        assert calls == ["run"]
        def generate():
            params = SamplingParams(temperature=0, max_tokens=len(case["expected_ids"]))
            output, = llm.generate([case["input_ids"]], params, use_tqdm=False)
            assert output["token_ids"] == case["expected_ids"]
        generate()
        report = exercise_slots(llm, case, generate)
        assert calls == ["run"]
        return {"pid": os.getpid(), "warmup": calls, "worker": report, "host_steps": exercise_host(llm, generate),
                "decode_decisions": exercise_scheduler(llm, generate)}
    finally:
        llm.exit()


if __name__ == "__main__":
    import json
    import sys
    from nanoxpu.trial import read_reference
    cases, reference = read_reference(sys.argv[2])
    print(json.dumps({**cold_start_and_probe(sys.argv[1], cases[0]), "reference_sha256": reference}))
