"""Compare scheduler configurations or trusted provider edits on a CPU engine."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from tempfile import TemporaryDirectory

from nanoxpu.deployment.state import atomic_json
from nanoxpu.trial import read_reference
from nanoxpu.utils.hashing import sha256_file


def cold_check(directory, model, reference, reference_hash, count):
    receipt = directory / "cold.json"
    if receipt.exists():
        raise ValueError("cold receipt already exists")
    with TemporaryDirectory() as state:
        run = subprocess.run([sys.executable, "-m", "nanoxpu", "evolve", "verify-trial",
                              str(directory / "trial.json"), "--model", model, "--reference", str(reference),
                              "--receipt", str(receipt)], capture_output=True, text=True, timeout=300,
                             env={**os.environ, "NANO_XPU_STATE_DIR": state})
    (directory / "cold.log").write_text(run.stdout + run.stderr, encoding="utf-8")
    if run.returncode or not receipt.is_file():
        return False
    try:
        data = json.loads(receipt.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return (isinstance(data, dict) and data.get("identity") == directory.name
            and data.get("reference_sha256") == reference_hash == sha256_file(reference)
            and type(data.get("cases")) is int and data["cases"] == count
            and type(data.get("pid")) is int and data["pid"] > 0 and data["pid"] != os.getpid()
            and data.get("status") == "cold_verified")


def verify_candidate_step(runner, values, cases):
    from nanoxpu import SamplingParams
    from nanoxpu.engine.scheduler import Scheduler
    from nanoxpu.engine.sequence import Sequence

    # Host Apply has emptied the allocator and invalidated every old prefix.
    scheduler = Scheduler(runner.config)
    try:
        requests = []
        for case in cases:
            seq = Sequence(case["input_ids"], SamplingParams(temperature=0, max_tokens=len(case["expected_ids"])))
            requests.append(seq)
            scheduler.add(seq)
        while not scheduler.is_finished():
            batch, prefill = scheduler.schedule()
            tokens = values["exec.step@1"](batch, prefill)
            if len(tokens) != len(batch):
                return False
            scheduler.postprocess(batch, tokens, prefill)
        return all(seq.completion_token_ids == case["expected_ids"] for seq, case in zip(requests, cases))
    finally:
        scheduler.atoms.close()


def run_campaign(model, reference, output, *, repeats, max_seqs, chunk, providers=(), atom="cpu_gqa"):
    from nanoxpu.engine.rank_change import ChangeRejected
    from nanoxpu import LLM, SamplingParams

    if repeats < 1 or max_seqs < 1 or chunk < 1:
        raise ValueError("repeats, max-seqs and chunk must be positive")
    reference = Path(reference).resolve()
    cases, _ = read_reference(reference)
    reference = Path(output).resolve() / "reference.json"
    prompts = [case["input_ids"] for case in cases]
    expected = [case["expected_ids"] for case in cases]
    params = [SamplingParams(temperature=0, max_tokens=len(ids)) for ids in expected]
    lengths = [len(a) + len(b) for a, b in zip(prompts, expected)]
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    atomic_json(reference, cases)
    reference_hash = sha256_file(reference)
    model = str(Path(model).resolve())
    llm = LLM(model, device="cpu", track_trial=True, max_model_len=max(lengths),
              max_num_seqs=max_seqs, max_num_batched_tokens=chunk,
              cpu_kv_blocks=sum((n + 255) // 256 for n in lengths))
    trials = []
    try:
        if max(lengths) > llm.model_runner.config.max_model_len:
            raise ValueError("campaign exceeds checkpoint context length")
        variants = ([("fcfs", max_seqs, source) for source in (None, *providers)] if providers else
                    [(profile, limit, None) for profile in ("fcfs", "greedy") for limit in sorted({1, max_seqs})])
        for profile, limit, source in variants:
            label = str(source) if source is not None else "builtin"
            if source is not None:
                runtime = llm.model_runner.platform_atoms
                try:
                    target = llm.stage_worker_source(atom, source)
                except (OSError, SyntaxError, ValueError) as exc:
                    trials.append({"provider": label, "correct": False, "staging_error": str(exc)})
                    atomic_json(root / "trials.json", trials)
                    continue
                try:
                    llm.apply_worker_atoms(target, base_identity=runtime.plan.identity, base_epoch=runtime.epoch,
                                           verify=lambda values: verify_candidate_step(llm.model_runner, values, cases))
                except ChangeRejected as exc:
                    trials.append({"provider": label, "target_plan": target.identity, "correct": False,
                                   "rejection": str(exc.__cause__)})
                    atomic_json(root / "trials.json", trials)
                    continue
            llm.apply_config("scheduler_policy", profile, base_epoch=llm.inspect_config()["epoch"])
            llm.apply_config("max_num_seqs", limit, base_epoch=llm.inspect_config()["epoch"])
            record = llm.trial_record()
            directory = root / record["identity"]
            if directory.exists():
                continue  # Identical source and effective configuration.
            llm.export_trial(directory)
            row = {"identity": record["identity"], "profile": profile, "limit": limit, "provider": label,
                   "elapsed_s": [], "correct": True}
            for iteration in range(repeats + 1):
                llm.scheduler.block_manager.invalidate_idle_prefixes()
                start = perf_counter()
                outputs = llm.generate(prompts, params, use_tqdm=False)
                elapsed = perf_counter() - start
                if [result["token_ids"] for result in outputs] != expected:
                    row["correct"] = False
                    break
                if iteration:
                    row["elapsed_s"].append(elapsed)
            if row["correct"]:
                row["median_s"] = median(row["elapsed_s"])
            trials.append(row)
            atomic_json(root / "trials.json", trials)
    finally:
        llm.exit()
    for row in sorted((r for r in trials if r["correct"]), key=lambda r: r["median_s"]):
        directory = root / row["identity"]
        row["cold_verified"] = cold_check(directory, model, reference, reference_hash, len(cases))
        atomic_json(root / "trials.json", trials)
        if row["cold_verified"]:
            result = {"selected": row["identity"], "median_s": row["median_s"], "tested": len(trials)}
            atomic_json(root / "selection.json", result)
            return result
    raise RuntimeError("no numerically correct cold-verified trial")
