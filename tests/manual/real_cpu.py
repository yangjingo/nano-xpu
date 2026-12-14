"""CPU acceptance with the pinned public Qwen3 checkpoint."""
import argparse
import asyncio
from contextlib import ExitStack
import gc
import json
import os
import secrets
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import httpx
import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nanoxpu import LLM, SamplingParams
from nanoxpu.engine.rank_change import ChangeRejected
from nanoxpu.utils.hashing import sha256_file
from tests.helpers.process import free_port, remove_temp_log
from tests.integration.test_router import process, wait_http
from tests.manual.cpu_drain import exercise_drain


MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
WEIGHTS = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
MAX_TOKENS = 8
PROMPT = "The capital of France is"
MESSAGES = [{"role": "user", "content": "What is the capital of France?"}]
PROVIDER = """from nanoxpu.atoms import Bound
from nanoxpu.vendor.cpu import CPUAttentionOps

class GQA(CPUAttentionOps):
    calls = 0
    def decode(self, *args, **kwargs):
        self.calls += 1
        return super().decode(*args, **kwargs)

def build(deps):
    return Bound(GQA())
"""


def reference(model, inputs):
    hf = AutoModelForCausalLM.from_pretrained(
        model, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
    ).eval()
    with torch.inference_mode():
        outputs = []
        for tokens in inputs:
            ids = torch.tensor([tokens])
            generated = hf.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                    temperature=1.0, top_p=1.0, top_k=50, repetition_penalty=1.0,
                                    eos_token_id=hf.config.eos_token_id, max_new_tokens=MAX_TOKENS,
                                    pad_token_id=hf.config.eos_token_id)
            outputs.append(generated[0, len(tokens):].tolist())
    del hf
    gc.collect()
    return outputs


def run_steps(llm, tokens, expected):
    llm.add_request(tokens, SamplingParams(temperature=0, max_tokens=MAX_TOKENS))
    seq = llm.scheduler.waiting[0]
    start = perf_counter()
    first = None
    prefill = []
    rss = psutil.Process().memory_info().rss
    while not llm.is_finished():
        before = llm.scheduler.step_epoch
        _, count = llm.step()
        assert before.next() == llm.scheduler.step_epoch == llm.model_runner.step_epoch
        if count > 0:
            prefill.append(count)
        if first is None and seq.num_completion_tokens:
            first = perf_counter()
        rss = max(rss, psutil.Process().memory_info().rss)
    elapsed = perf_counter() - start
    assert seq.completion_token_ids == expected, (seq.completion_token_ids, expected)
    assert not llm.scheduler.block_manager.used_block_ids
    assert not any(block.ref_count for block in llm.scheduler.block_manager.blocks)
    return {"prefill_batches": prefill, "ttft_ms": (first - start) * 1000,
            "tpot_ms": (elapsed - (first - start)) * 1000 / max(1, len(expected) - 1),
            "output_tokens_per_s": len(expected) / elapsed, "sampled_peak_rss_mib": rss / 2**20}


def interrupt_commit(model, source, options, case, point, threads):
    """Fault injection in a disposable CPU process before a decision or before Resume."""
    torch.set_num_threads(threads)
    from nanoxpu.campaign import verify_candidate_step
    llm = LLM(model, **options)
    llm.apply_config("max_num_seqs", 1, base_epoch=0)
    run_steps(llm, case["input_ids"], case["expected_ids"])
    runner = llm.model_runner
    target = llm.stage_worker_source("cpu_gqa", source)
    journal = runner.change_journal
    decide = journal.decide

    def crash(txid, decision):
        if point == "pending":
            os._exit(73)
        decide(txid, decision)
        if decision == point:
            os._exit(73)

    journal.decide = crash
    llm.apply_worker_atoms(target, base_identity=runner.platform_atoms.plan.identity,
                           verify=lambda values: verify_candidate_step(runner, values, [case]) and point != "abort")
    raise AssertionError("fault injection did not run")


def exercise_takeover(root, model, case, point="commit"):
    import multiprocessing
    from nanoxpu.change_journal import ChangeJournal
    from nanoxpu.campaign import verify_candidate_step
    options = dict(device="cpu", instance_id="r5-takeover-" + point, max_num_seqs=2, track_trial=point != "pending",
                   max_model_len=512, max_num_batched_tokens=128, cpu_kv_blocks=8)
    threads = torch.get_num_threads()
    process = multiprocessing.get_context("spawn").Process(
        target=interrupt_commit, args=(model, root / "candidate.py", options, case, point, threads))
    process.start()
    try:
        process.join(120)
        assert process.exitcode == 73, process.exitcode
    finally:
        if process.is_alive():
            process.kill()
            process.join(10)
    journal = ChangeJournal.for_instance(options["instance_id"])
    lost = journal.read()
    assert lost["phase"] == ("pending" if point == "pending" else "decided")
    assert lost["decision"] == (None if point == "pending" else point)
    expected = "target" if point == "commit" else "base"
    epoch = int(point == "commit")
    assert lost["processes"][0]["pid"] == process.pid
    assert lost["step_epoch"] > 0

    def verify(runner, reports):
        assert reports[0]["generation"] != lost["generation"]
        assert reports[0]["completed_steps"] == 0
        assert reports[0]["epoch"] == epoch and reports[0]["plan_identity"] == lost[expected]
        return verify_candidate_step(runner=runner, values={"exec.step@1": runner.step_executor}, cases=[case])

    def reject(field, **changes):
        try:
            LLM.recover_group(model, txid=lost["txid"], verify=verify, **dict(options, **changes))
        except ValueError as exc:
            assert str(exc) == "recovery execution context mismatch: " + field, str(exc)
            assert journal.read() == lost
        else:
            raise AssertionError("takeover accepted changed " + field)

    reject("launch.cpu_kv_blocks", cpu_kv_blocks=9)
    try:
        torch.set_num_threads(1 if threads != 1 else 2)
        reject("hardware.threads")
    finally:
        torch.set_num_threads(threads)
    llm = LLM.recover_group(model, txid=lost["txid"], verify=verify, **options)
    try:
        assert llm.scheduler.max_num_seqs == 1
        if options["track_trial"]:
            assert llm.trial_record()["identity"] == lost["trials"][expected]
        run_steps(llm, case["input_ids"], case["expected_ids"])
        resumed = journal.read()
        assert resumed["phase"] == "resumed" and resumed["identity"] == lost[expected]
        assert resumed["decision"] == ("commit" if point == "commit" else "abort")
        assert resumed["processes"][0]["pid"] == os.getpid()
        assert resumed["prior_safe_point"] == {"generation": lost["generation"], "step_epoch": lost["step_epoch"]}
        assert resumed["step_epoch"] == 0
        return {"transaction": lost["txid"], "lost_pid": process.pid, "new_pid": os.getpid(),
                "prior_safe_point": resumed["prior_safe_point"], "restart_step": resumed["step_epoch"],
                "epoch": epoch, "identity": resumed["identity"], "phase": resumed["phase"],
                "decision": resumed["decision"], "trial": lost["trials"][expected], "threads": threads,
                "wrong_layout_rejected": True, "wrong_threads_rejected": True}
    finally:
        llm.exit()


def exercise_runtime(root, model, short, long, outputs):
    llm = LLM(model, device="cpu", max_num_batched_tokens=128, max_model_len=512,
              max_num_seqs=2, cpu_kv_blocks=8, track_trial=True)
    runtime, scheduler = llm.model_runner.platform_atoms, llm.scheduler.atoms
    try:
        locks = llm.model_runner.runtime_snapshot()["kernel_locks"]
        assert set(locks) == {"gqa", "collective", "local_ffn", "dense_ops", "pointwise", "sampler"}
        assert len(set(locks.values())) == 6 and all(len(v) == 64 for v in locks.values())
        def ownership():
            return {r["id"]: (r["instance_id"], r["leases"]) for scope in (runtime, scheduler)
                    for r in scope.snapshot()["atoms"] if r["leases"]}
        owners = ownership()
        assert {name: leases for name, (_, leases) in owners.items()} == {
            "model_weights": ["buffer:weights"], "physical_kv": ["buffer:kv_pages"],
            "blocks": ["buffer:logical_blocks"], "requests": ["buffer:request_queues"]}
        rows = {r["id"]: r for r in runtime.snapshot()["atoms"]}
        assert rows["cpu_device"]["flags"] == ["device"]
        assert rows["warmup"]["config"]["unused"] == []
        assert "cpu_kv_blocks" in rows["physical_kv"]["config"]["observed"]
        cold = run_steps(llm, long, outputs[1])
        warm = run_steps(llm, long, outputs[1])
        assert len(cold["prefill_batches"]) >= 3
        assert sum(cold["prefill_batches"]) == len(long)
        assert sum(warm["prefill_batches"]) == len(long) - 256
        batched = llm.generate([short, long], SamplingParams(temperature=0, max_tokens=MAX_TOKENS), use_tqdm=False)
        assert [result["token_ids"] for result in batched] == outputs[:2]

        runner = llm.model_runner
        runtime = runner.platform_atoms
        weights = runtime.get("model.weights@1").model
        pool = runtime.get("kv.physical@1").cache
        body = root / "candidate.py"
        body.write_text(PROVIDER, encoding="utf-8")
        target = llm.stage_worker_source("cpu_gqa", body)
        base = runtime.plan.identity
        before = runtime.reference("exec.step@1")

        def verify(values):
            from nanoxpu.engine.sequence import Sequence
            seq = Sequence(short, SamplingParams(temperature=0))
            seq.num_scheduled_tokens = len(short)
            # Check the new model using a real forward before the commit barrier.
            # The scheduler is empty and idle prefix metadata has been invalidated.
            slots = (len(short) + seq.block_size - 1) // seq.block_size
            seq.block_table = list(range(slots))
            return values["exec.step@1"]([seq], True) == outputs[0][:1]

        at = perf_counter()
        original_trial = llm.trial_record()["identity"]
        def prepare():
            return llm.prepare_change("worker", target, base_identity=base, base_epoch=0,
                                      base_trial=original_trial, verify=verify)
        ticket = prepare()
        assert "cpu_gqa" in ticket.affected and ticket.step == runner.step_epoch
        llm.abort_change(ticket)
        assert runtime.plan.identity == base and runner.change_journal.read() is None
        result = llm.execute_change(prepare())
        record = llm.trial_record()
        assert record["inputs"]["kernel_locks"] == {k: v for k, v in locks.items() if k != "gqa"}
        candidate_trial = record["identity"]
        assert runner.change_journal.read()["trials"] == {"base": original_trial, "target": candidate_trial}
        assert result["epoch"] == runtime.epoch == 1
        apply_ms = (perf_counter() - at) * 1000
        assert {"model_weights", "physical_kv"} <= set(result["retained_state"])
        assert runtime.get("model.weights@1").model is weights
        assert runtime.get("kv.physical@1").cache is pool
        assert runner.change_journal.read()["decision"] == "commit"
        assert runner.change_journal.read()["step_epoch"] == llm.scheduler.step_epoch.number
        try:
            before.get()
        except RuntimeError as exc:
            assert "stale service reference" in str(exc)
        else:
            raise AssertionError("old step was accepted")
        run_steps(llm, short, outputs[0])
        assert runtime.get("attention.gqa@1").calls > 0

        bad = root / "bad.py"
        bad.write_text(PROVIDER.replace(
            "    calls = 0", "    def prefill(self, *args, **kwargs):\n        raise ValueError('candidate forward failed')\n    calls = 0"),
            encoding="utf-8")
        rejected = llm.stage_worker_source("cpu_gqa", bad)
        at = perf_counter()
        try:
            llm.apply_worker_atoms(rejected, base_identity=target.identity, verify=verify)
        except ChangeRejected as exc:
            assert "candidate forward failed" in str(exc.__cause__)
        else:
            raise AssertionError("broken candidate was accepted")
        rollback_ms = (perf_counter() - at) * 1000
        assert runtime.plan.identity == target.identity and llm.apply_healthy()
        assert runtime.epoch == 1
        assert runner.change_journal.read()["decision"] == "abort"
        assert runner.change_journal.read()["step_epoch"] == llm.scheduler.step_epoch.number
        assert runtime.get("model.weights@1").model is weights
        assert runtime.get("kv.physical@1").cache is pool
        run_steps(llm, short, outputs[0])
        prior_trial = llm.trial_record()["identity"]
        config = llm.apply_config("max_num_seqs", 1, base_epoch=0)
        assert llm.trial_record()["identity"] != prior_trial
        assert config["bindings"]["max_num_seqs"]["value"] == 1 and llm.scheduler.max_num_seqs == 1
        assert config["bindings"]["max_num_seqs_capacity"]["value"] == 2
        try:
            llm.apply_worker_atoms(rejected, base_identity=target.identity, base_trial=prior_trial, verify=verify)
        except ValueError as exc:
            assert "stale trial" in str(exc)
        else:
            raise AssertionError("accepted a trial prepared against a different configuration")
        config = llm.apply_config("scheduler_policy", "greedy", base_epoch=1)
        assert config["epoch"] == 2 and config["bindings"]["scheduler_policy"]["value"] == "greedy"
        run_steps(llm, short, outputs[0])
        record = llm.trial_record()
        llm.export_trial(root / "archive")
        assert ownership() == owners
        return {"owned_buffers": owners, "trial_identity": record["identity"], "cold": cold,
                "prefix_hit": warm, "apply_ms": apply_ms, "rollback_ms": rollback_ms,
                "retained": result["retained_state"], "selected_plan": target.identity}
    finally:
        llm.exit()
        for scope in (runtime, scheduler):
            assert not scope.resources.buffers and not scope.flags.overrides and not scope.resources.streams


def check_response(client, url, expected, tokenizer):
    payload = {"model": "qwen-cpu", "messages": MESSAGES, "max_tokens": MAX_TOKENS, "temperature": 0}
    response = client.post(url + "/v1/chat/completions", json=payload)
    response.raise_for_status()
    output = response.json()
    assert output["choices"][0]["message"]["content"] == tokenizer.decode(expected, skip_special_tokens=True)
    assert output["usage"]["completion_tokens"] == len(expected)
    return output["choices"][0]["message"]["content"]


def check_stream(client, base_url, expected):
    payload = {"model": "qwen-cpu", "messages": MESSAGES, "max_tokens": MAX_TOKENS,
               "temperature": 0, "stream": True}
    chunks = []
    with client.stream("POST", base_url + "/v1/chat/completions", json=payload) as response:
        response.raise_for_status()
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("data: "):
                chunks.append(line[6:])
    return validate_stream(chunks, expected)


def validate_stream(chunks, expected):
    assert chunks and chunks[-1] == "[DONE]"
    events = [json.loads(item) for item in chunks[:-1]]
    choices = [event["choices"][0] for event in events]
    pieces = [choice["delta"]["content"] for choice in choices if "content" in choice["delta"]]
    assert len(pieces) > 1 and "".join(pieces) == expected
    assert choices[-1]["finish_reason"] in ("stop", "length")
    assert len({event["id"] for event in events}) == 1
    return {"chunks": len(pieces), "text": "".join(pieces), "finish_reason": choices[-1]["finish_reason"]}


def exercise_http(root, model, expected, tokenizer, router):
    worker_port, router_port, dist_port = free_port(), free_port(), free_port()
    worker_url = f"http://127.0.0.1:{worker_port}"
    command = [sys.executable, "-m", "nanoxpu", "_worker", model, "--device", "cpu",
               "--served-model-name", "qwen-cpu", "--port", str(worker_port),
               "--distributed-port", str(dist_port), "--max-model-len", "512",
               "--max-num-batched-tokens", "128", "--max-num-seqs", "1", "--cpu-kv-blocks", "8"]
    with ExitStack() as stack, httpx.Client(timeout=60, trust_env=False) as client:
        log = root / "real-worker.log"
        stack.callback(remove_temp_log, log)
        token = secrets.token_urlsafe(32)
        command.append("--track-trial")
        worker = stack.enter_context(process(command, log, env={**os.environ, "NANO_XPU_INTERNAL_TOKEN": token}))
        wait_http(worker_url, worker, log)
        output = {"http": check_response(client, worker_url, expected, tokenizer)}
        response = client.get(worker_url + "/internal/atoms", headers={"Authorization": "Bearer " + token})
        response.raise_for_status()
        snapshot = response.json()
        assert snapshot["engine"]["load_order"] == ["service_engine", "service_capabilities"]
        assert all(row["status"] == "ACTIVE" for row in snapshot["engine"]["atoms"])
        trial = snapshot["runtime"]["trial"]
        assert trial["inputs"]["kernel_locks"]["gqa"] == snapshot["runtime"]["local_worker"]["kernel_locks"]["gqa"]
        output["http_trial"] = trial["identity"]
        output["stream"] = check_stream(client, worker_url, output["http"])
        if router:
            url = f"http://127.0.0.1:{router_port}"
            command = [router, "--host", "127.0.0.1", "--port", str(router_port), "--policy", "round_robin",
                       "--health-check-endpoint", "/ready", "--disable-retries", "--worker-urls", worker_url]
            log = root / "real-router.log"
            stack.callback(remove_temp_log, log)
            child = stack.enter_context(process(command, log))
            wait_http(url, child, log, "/health")
            for _ in range(100):
                workers = client.get(url + "/workers").json().get("workers", [])
                if any(entry.get("is_healthy") for entry in workers):
                    break
                sleep(0.1)
            output["router"] = check_response(client, url, expected, tokenizer)
        return output


def check_cold_verification(root, model, reference, identity):
    def verify(path, receipt, state):
        return subprocess.run(
            [sys.executable, "-m", "nanoxpu", "evolve", "verify-trial", str(root / "archive" / "trial.json"),
             "--model", model, "--reference", str(path), "--receipt", str(receipt)],
            timeout=180, capture_output=True, text=True,
            env={**os.environ, "NANO_XPU_STATE_DIR": str(root / state)})

    receipt = root / "cold.json"
    accepted = verify(reference, receipt, "independent-state")
    assert accepted.returncode == 0, accepted.stderr
    proof = json.loads(receipt.read_text(encoding="utf-8"))
    cases = json.loads(reference.read_text(encoding="utf-8"))
    assert proof == json.loads(accepted.stdout)
    assert proof["status"] == "cold_verified" and proof["identity"] == identity
    assert proof["reference_sha256"] == sha256_file(reference) and proof["cases"] == len(cases) == 2
    assert proof["pid"] > 0 and proof["pid"] != os.getpid()

    # Change only the final expected token of the long case, never the HF reference itself.
    cases[-1]["expected_ids"][-1] ^= 1
    wrong = root / "wrong-reference.json"
    wrong.write_text(json.dumps(cases), encoding="utf-8")
    rejected_receipt = root / "rejected.json"
    rejected = verify(wrong, rejected_receipt, "rejection-state")
    assert rejected.returncode == 1, rejected.stderr
    mismatch = "evolution failed: cold greedy token IDs differ from independent reference"
    assert mismatch in rejected.stderr.splitlines(), rejected.stderr
    assert not rejected_receipt.exists()
    assert json.loads(receipt.read_text(encoding="utf-8")) == proof
    return proof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--router")
    parser.add_argument("--reference-output", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    model = str(args.model.resolve())
    assert sha256_file(args.model / "model.safetensors") == WEIGHTS
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    short = tokenizer.encode(PROMPT)
    long = tokenizer.encode("Explain what follows. " + " orange" * 320 + "\nThe capital of France is")
    chat = tokenizer.apply_chat_template(MESSAGES, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    expected = reference(model, (short, long, chat))
    with TemporaryDirectory(prefix="nano-real-cpu-") as folder:
        root = Path(folder)
        os.environ["NANO_XPU_STATE_DIR"] = str(root / "state")
        report = exercise_runtime(root, model, short, long, expected)
        gc.collect()
        refs = [{"input_ids": ids, "expected_ids": result} for ids, result in zip((short, long), expected)]
        report["coordinator_takeover"] = exercise_takeover(root, model, refs[0])
        report["abort_recovery"] = {point: exercise_takeover(root, model, refs[0], point)
                                    for point in ("pending", "abort")}
        gc.collect()
        reference_path = root / "reference.json"
        reference_path.write_text(json.dumps(refs), encoding="utf-8")
        if args.reference_output:
            args.reference_output.write_bytes(reference_path.read_bytes())
        report["cold_verification"] = check_cold_verification(root, model, reference_path, report["trial_identity"])
        report["wrong_token_rejected"] = True
        slots = subprocess.check_output([sys.executable, "-m", "tests.manual.cpu_slots", model, str(reference_path)],
            timeout=300, text=True, env={**os.environ, "NANO_XPU_STATE_DIR": str(root / "slot-state")})
        report["component_probes"] = json.loads(slots)
        assert report["component_probes"]["pid"] != os.getpid()
        assert report["component_probes"]["reference_sha256"] == report["cold_verification"]["reference_sha256"]
        report["active_drain"] = asyncio.run(exercise_drain(
            model, MESSAGES, expected[2], tokenizer.decode(expected[2], skip_special_tokens=True)))
        gc.collect()
        cli = subprocess.check_output([sys.executable, "-m", "nanoxpu", "generate", model, PROMPT],
                                      text=True, timeout=90)
        assert json.loads(cli)["token_ids"] == expected[0]
        report.update(exercise_http(root, model, expected[2], tokenizer, args.router))
    report.update(model_id=MODEL_ID, revision=REVISION, weights_sha256=WEIGHTS, torch=torch.__version__,
                  threads=torch.get_num_threads(), hf_token_ids=expected, cli=json.loads(cli))
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
