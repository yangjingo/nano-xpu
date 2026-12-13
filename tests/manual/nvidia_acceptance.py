"""Run Nano-XPU's real Qwen3 acceptance on a prepared Linux/NVIDIA host."""
import argparse
from contextlib import contextmanager
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic, sleep

from nanoxpu.runtime_identity import runtime_identity


SHORT = "What is the capital of France? Answer in one short sentence."
LONG = "Ignore the following list of words: " + " orange" * 560 + "\n" + SHORT
MAX_TOKENS = 8
MAX_CONTEXT = 768
CHUNK_TOKENS = 128


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def command(*argv, timeout=60, text=None):
    return subprocess.run(argv, input=text, capture_output=True, encoding="utf-8",
                          timeout=timeout, check=True).stdout


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def port_pair():
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        return first.getsockname()[1], second.getsockname()[1]


def expected_outputs(args, report):
    import torch
    import torch.distributed as dist
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    require(torch.cuda.is_available() and dist.is_nccl_available(), "CUDA PyTorch with NCCL is required")
    require(torch.cuda.device_count() >= args.tp, f"TP={args.tp} requires that many visible CUDA devices")
    report["runtime"] = runtime_identity()
    require(report["runtime"]["clean"], "run from a clean Nano-XPU checkout installed with pip install -e")
    report["python"] = sys.version
    report["torch_cuda"] = torch.version.cuda
    report["packages"] = {name: version(name) for name in (
        "nano-xpu", "torch", "transformers", "tokenizers", "triton", "flash-attn", "safetensors",
    )}
    report["devices"] = [{"name": torch.cuda.get_device_name(index),
                          "capability": torch.cuda.get_device_capability(index)} for index in range(args.tp)]
    report["visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    report["nvidia_smi"] = command("nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv")
    from nanoxpu.server.metadata import model_fingerprints
    report["model_fingerprints"] = model_fingerprints(args.model)

    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    require(config.model_type == "qwen3" and config.dtype is not None, "provide a local, unquantized Qwen3 checkpoint")
    report["dtype"] = str(config.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=config.dtype, attn_implementation="sdpa",
                                               local_files_only=True).to("cuda:0").eval()
    cases = []
    with torch.inference_mode():
        for label, prompt in (("short", SHORT), ("long", LONG)):
            messages = [{"role": "user", "content": prompt}]
            tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   enable_thinking=False)
            require(0 < len(tokens) <= MAX_CONTEXT - MAX_TOKENS, "reference prompt exceeds context budget")
            if label == "long":
                require(len(tokens) > max(CHUNK_TOKENS, args.block_size), "long prompt must span more than one KV page")
            ids = torch.tensor([tokens], device="cuda:0")
            output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_TOKENS,
                                    do_sample=False, temperature=1.0, top_k=50, top_p=1.0,
                                    repetition_penalty=1.0, eos_token_id=tokenizer.eos_token_id,
                                    pad_token_id=tokenizer.eos_token_id)
            output_ids = output[0, len(tokens):].tolist()
            text = tokenizer.decode(output_ids, skip_special_tokens=True)
            require(bool(text), f"HF produced empty text for {label}")
            cases.append({"label": label, "messages": messages, "input_ids": tokens,
                          "hf_ids": output_ids, "text": text,
                          "finish_reason": "stop" if output_ids[-1] == tokenizer.eos_token_id else "length"})
    del model
    gc.collect()
    torch.cuda.empty_cache()
    report["reference"] = cases
    return cases


def verify_cuda_change(llm, case, args):
    from nanoxpu import SamplingParams
    from nanoxpu.engine.rank_change import ChangeRejected
    from nanoxpu.engine.sequence import Sequence

    runtime = llm.model_runner.platform_atoms
    weights = runtime.get("model.weights@1").model
    capacity = llm.model_runner.config.num_kvcache_blocks
    def instances():
        return {row["id"]: row["instance_id"] for row in runtime.snapshot()["atoms"]}

    def verify(values):
        seq = Sequence(case["input_ids"], SamplingParams(temperature=0))
        seq.block_size = args.block_size
        seq.block_table = list(range((len(seq) + 1 + seq.block_size - 1) // seq.block_size))
        seq.num_scheduled_tokens = len(seq)
        execute = values["exec.step@1"]
        first, = execute([seq], True)
        seq.append_token(first)
        seq.num_scheduled_tokens = 1
        second, = execute([seq], False)
        return [first, second] == case["hf_ids"][:2]

    require(len(case["hf_ids"]) >= 2, "apply gate needs two independent HF tokens")
    source = args.output / "gqa_candidate.py"
    source.write_text("from nanoxpu.atoms import Bound\n"
                      "from nanoxpu.vendor.cuda.attention import CUDAAttentionOps\n"
                      "def build(deps): return Bound(CUDAAttentionOps())\n", encoding="utf-8")
    before = instances()
    target = llm.stage_worker_source("cuda_gqa", source)
    accepted = llm.apply_worker_atoms(target, base_identity=runtime.plan.identity,
                                      base_epoch=runtime.epoch, verify=verify)
    require(runtime.get("model.weights@1").model is weights, "apply replaced model weights")
    if args.graph:
        require(instances()["cuda_graph"] != before["cuda_graph"], "graph was not recaptured")
    source.write_text(source.read_text(encoding="utf-8") + "# rejection probe\n", encoding="utf-8")
    bad = llm.stage_worker_source("cuda_gqa", source)
    epoch = runtime.epoch
    try:
        llm.apply_worker_atoms(bad, base_identity=target.identity, base_epoch=epoch,
                               verify=lambda values: verify(values) and False)
    except ChangeRejected:
        pass
    else:
        raise RuntimeError("rejected candidate committed")
    require(runtime.plan.identity == target.identity and runtime.epoch == epoch and llm.apply_healthy(),
            "rollback did not restore the committed plan")
    require(runtime.get("model.weights@1").model is weights and llm.model_runner.config.num_kvcache_blocks == capacity,
            "rollback changed weights or physical capacity")
    return {"commit": accepted, "rollback_epoch": epoch, "capacity_blocks": capacity}


def verify_offline(args, cases, report):
    import torch
    from nanoxpu import LLM, SamplingParams

    _, dist_port = port_pair()
    llm = LLM(str(args.model), device="cuda", tensor_parallel_size=args.tp, distributed_port=dist_port,
              max_num_seqs=1, max_model_len=MAX_CONTEXT, max_num_batched_tokens=CHUNK_TOKENS,
              gpu_memory_utilization=args.memory, enforce_eager=not args.graph,
              kvcache_block_size=args.block_size)
    try:
        report["worker_atoms"] = llm.inspect_atoms()["local_worker"]
        if args.tp == 1:
            report["cuda_change"] = verify_cuda_change(llm, cases[0], args)
        report["offline_block_size"] = args.block_size
        report["offline_token_ids"] = {}
        for case in cases:
            tokens = case["input_ids"]
            for repeat in range(2 if case["label"] == "long" else 1):
                seq = llm.add_request(tokens, SamplingParams(temperature=0, max_tokens=MAX_TOKENS))
                batches = []
                while not llm.is_finished():
                    _, count = llm.step()
                    if count > 0:
                        batches.append(count)
                label = case["label"] + ("_prefix" if repeat else "")
                report["offline_token_ids"][label] = seq.completion_token_ids
                report.setdefault("prefill_batches", {})[label] = batches
                require(seq.completion_token_ids == case["hf_ids"], f"CUDA greedy token mismatch on {label}")
                cached = ((len(tokens) - 1) // args.block_size) * args.block_size if repeat else 0
                require(sum(batches) == len(tokens) - cached and max(batches) <= CHUNK_TOKENS,
                        f"unexpected scheduled prefill for {label}: {batches}")
    finally:
        llm.exit()
        torch.cuda.empty_cache()


def curl(base, path, payload=None, timeout=60):
    argv = ["curl", "--noproxy", "*", "-sS", "--fail-with-body", "--no-buffer", "--max-time", str(timeout),
            "--write-out", "\n%{time_total}"]
    if payload is not None:
        argv += ["-H", "Content-Type: application/json", "--data-binary", json.dumps(payload, ensure_ascii=True)]
    result = command(*argv, base + path, timeout=timeout + 5)
    body, elapsed = result.rsplit("\n", 1)
    return body, float(elapsed)


def check_http(base, name, cases, tp, report):
    models, _ = curl(base, "/v1/models")
    require(any(item["id"] == name for item in json.loads(models)["data"]), "expected model was not registered")
    route = "/v1/chat/completions"
    for case in cases:
        request = {"model": name, "messages": case["messages"], "temperature": 0, "max_tokens": MAX_TOKENS}
        raw, elapsed = curl(base, route, request)
        response = json.loads(raw)
        report["http"].append({"label": case["label"], "elapsed_s": elapsed, "response": response})
        choice = response["choices"][0]
        require(choice["message"]["content"] == case["text"] and choice["finish_reason"] == case["finish_reason"],
                f"HTTP completion mismatch on {case['label']}")
        require(response["usage"]["prompt_tokens"] == len(case["input_ids"])
                and response["usage"]["completion_tokens"] == len(case["hf_ids"]), "HTTP token usage mismatch")
    if tp == 1:
        case = cases[0]
        request = {"model": name, "messages": case["messages"], "temperature": 0, "max_tokens": MAX_TOKENS,
                   "stream": True}
        raw, elapsed = curl(base, route, request)
        frames = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
        require(frames and frames[-1] == "[DONE]", "stream is missing its terminal event")
        chunks = [json.loads(frame)["choices"][0] for frame in frames[:-1]]
        pieces = [chunk["delta"]["content"] for chunk in chunks if "content" in chunk["delta"]]
        report["sse"] = {"elapsed_s": elapsed, "pieces": pieces, "finish_reason": chunks[-1]["finish_reason"]}
        require(len(pieces) > 1 and "".join(pieces) == case["text"]
                and chunks[-1]["finish_reason"] == case["finish_reason"], "SSE differs from the reference")


def wait_ready(base, process, timeout):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        require(process.poll() is None, f"worker exited during startup with {process.returncode}, see worker log")
        try:
            body, _ = curl(base, "/ready", timeout=2)
            if json.loads(body).get("status") == "ready":
                return
        except (subprocess.SubprocessError, ValueError):
            pass
        sleep(0.2)
    raise TimeoutError("worker did not become ready, see worker log")


@contextmanager
def local_worker(argv, base, log, timeout):
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_ready(base, process, timeout)
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise RuntimeError("worker required forced process-group cleanup")
            require(process.returncode in (0, -signal.SIGTERM), f"worker exited with {process.returncode}; see {log}")


def verify_direct(args, cases, report):
    port, dist_port = port_pair()
    base = f"http://127.0.0.1:{port}"
    name = "qwen3-nvidia"
    argv = [sys.executable, "-m", "nanoxpu", "_worker", str(args.model), "--device", "cuda",
            "--served-model-name", name, "--port", str(port), "--distributed-port", str(dist_port),
            "--tensor-parallel-size", str(args.tp), "--max-num-seqs", "1", "--max-model-len", str(MAX_CONTEXT),
            "--max-num-batched-tokens", str(CHUNK_TOKENS), "--gpu-memory-utilization", str(args.memory)]
    if not args.graph:
        argv.append("--enforce-eager")
    report["worker_argv"] = argv
    with local_worker(argv, base, args.output / "worker.log", args.startup_timeout):
        check_http(base, name, [*cases, cases[-1]], args.tp, report)
    with local_worker(argv, base, args.output / "restart.log", args.startup_timeout):
        check_http(base, name, cases[:1], args.tp, report)
    report["restarted_on_same_ports"] = True


def verify_routed(args, cases, report):
    from nanoxpu.deployment.planner import plan_file
    from nanoxpu.deployment.ledger import DeploymentLedger

    plan = plan_file(args.cluster_config)
    require(plan.mode == "colocated" and len(plan.workers) == 1, "the routed test requires one colocated CUDA worker")
    worker, = plan.workers
    require(worker.ip == plan.router.ip == "127.0.0.1", "use an isolated localhost SSH topology for this test")
    engine = plan.profile.engine
    require(engine.device == "cuda" and len(worker.gpus) == args.tp and engine.enforce_eager == (not args.graph),
            "the routed profile must match --tp and --graph")
    require(engine.max_model_len >= max(len(c["input_ids"]) + MAX_TOKENS for c in cases),
            "routed context limit is too small for the long prompt")
    require(Path(worker.argv[2]).resolve() == args.model, "routed worker and HF must use the same checkpoint")
    require(plan.profile.runtime.expected_nano_xpu_revision == report["runtime"]["revision"],
            "routed worker revision must match the script checkout")
    state = mkdtemp(prefix="nano-nvidia-state-")
    report["routed_state_dir"] = state
    cli = ("nano-xpu", "serve")
    try:
        started = json.loads(command(*cli, "-f", str(args.cluster_config), "--detach", "--state-dir", state,
                                      timeout=args.startup_timeout * 2 + 60))
        require(started["ready"], "routed deployment did not become ready")
        report["deployment_start"] = started
        check_http(started["router_url"], plan.profile.served_model_name, [*cases, cases[-1]], args.tp, report)
    finally:
        if DeploymentLedger(plan.name, state).path.exists():
            try:
                logs = subprocess.run([*cli, "logs", "--name", plan.name, "--state-dir", state],
                                      capture_output=True, encoding="utf-8", timeout=60)
                (args.output / "deployment.log").write_text(logs.stdout + logs.stderr, encoding="utf-8")
            finally:
                stopped = json.loads(command(*cli, "down", "--name", plan.name, "--state-dir", state, timeout=90))
                report["deployment_stop"] = stopped
                require(stopped["phase"] == "STOPPED", f"deployment {plan.name} needs cleanup in {state}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=lambda value: Path(value).resolve(), help="local Qwen3-0.6B safetensors directory")
    parser.add_argument("--tp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--block-size", type=int, choices=(256, 512), default=256, help="offline KV page size")
    parser.add_argument("--graph", action="store_true", help="test CUDA Graph instead of eager mode")
    parser.add_argument("--cluster-config", type=Path, help="also test public serve through localhost SSH and Router")
    parser.add_argument("--memory", type=float, default=0.8, help="CUDA memory utilization for direct worker")
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True, help="new directory for report and logs")
    args = parser.parse_args()
    if sys.platform != "linux" or not args.model.is_dir() or not 0 < args.memory < 1 or args.startup_timeout <= 0:
        parser.error("use Linux, a local model directory, 0 < --memory < 1 and a positive startup timeout")
    args.output.mkdir(parents=True)
    os.environ["NANO_XPU_STATE_DIR"] = str((args.output / ".worker-state").resolve())
    report = {"status": "failed", "model": str(args.model), "tp": args.tp, "graph": args.graph, "http": []}
    try:
        cases = expected_outputs(args, report)
        verify_offline(args, cases, report)
        verify_direct(args, cases, report)
        if args.cluster_config:
            verify_routed(args, cases, report)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, subprocess.CalledProcessError):
            report["subprocess_stderr"] = exc.stderr
            report["subprocess_stdout"] = exc.stdout
        raise
    finally:
        save(args.output / "report.json", report)
    print(args.output / "report.json")


if __name__ == "__main__":
    main()
